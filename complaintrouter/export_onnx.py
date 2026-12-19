"""Export a fine-tuned run to ONNX, quantise it to int8, and bundle it for serving.

    python -m complaintrouter.export_onnx --run runs/modernbert --out models/router

Needs <run>/final (from complaintrouter.train) and <run>/metrics.json (from
complaintrouter.evaluate, which holds the temperature and routing threshold).
A sample of validation data (--calib-n) recalibrates temperature and threshold on the int8 model.
The output folder is all the server needs:
    model.onnx            int8 model (the fp32 one is kept as model_fp32.onnx unless --drop-fp32)
    tokenizer.json        fast tokenizer, used without transformers/torch
    router_config.json    labels, max length, temperature, threshold
    export_report.json    int8 calibration and fp32-vs-torch/int8-vs-fp32 validation checks
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from complaintrouter.calibration import choose_threshold, fit_temperature, softmax
from complaintrouter.labels import DISPLAY_NAMES, LABELS


def export(run: Path, out: Path, opset: int = 17) -> Path:
    final = run / "final"
    tok = AutoTokenizer.from_pretrained(final)
    # Eager attention exports to plain ONNX ops on every model type.
    model = AutoModelForSequenceClassification.from_pretrained(final, attn_implementation="eager").eval()
    enc = tok(["example complaint about my credit card", "a second, longer example complaint text"],
              padding=True, return_tensors="pt")
    out.mkdir(parents=True, exist_ok=True)
    fp32 = out / "model_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"]), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    return fp32


def quantize(fp32: Path, int8: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    # Chosen with complaintrouter.quant_sweep (ModernBERT, 300 val complaints, fp32 acc 0.850):
    #   per-channel MatMul + reduce_range   acc 0.843, agrees with fp32 on 94%
    #   per-tensor MatMul + reduce_range    acc 0.837, 91%
    #   per-tensor, without reduce_range    acc ~0.62, 66%   (the old default)
    #   per-channel, without reduce_range   acc 0.000         (garbage)
    # reduce_range (7-bit weights) avoids int16 overflow in x86 CPUs' u8*s8 kernels without VNNI;
    # without it the outputs are wrong on such CPUs. Embeddings (Gather) and the Gemm head stay fp32.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True,
                     op_types_to_quantize=["MatMul"], extra_options={"MatMulConstBOnly": True})


def write_config(run: Path, out: Path) -> dict:
    tok = AutoTokenizer.from_pretrained(run / "final")
    metrics_path = run / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(f"{metrics_path} missing: run `python -m complaintrouter.evaluate {run}` first")
    metrics = json.loads(metrics_path.read_text())
    train_cfg = json.loads((run / "final" / "router_train.json").read_text())
    cfg = {
        "labels": LABELS,
        "display_names": DISPLAY_NAMES,
        "max_length": train_cfg["max_length"],
        "base_model": train_cfg["base_model"],
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "temperature": metrics["temperature"],
        "threshold": metrics["threshold"],
        "target_precision": metrics["target_precision"],
        "source_run": str(run),
    }
    (out / "router_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def check(run: Path, out: Path, data: Path, n: int, target_precision: float, calib_n: int) -> dict:
    """Recalibrate int8 on up to calib_n validation examples and compare exports on up to n."""
    from complaintrouter.inference import ComplaintRouter
    from complaintrouter.io import load_split

    df = load_split(data, "val", limit=calib_n or None)
    texts, labels = df["text"].tolist(), df["label_id"].to_numpy()
    r32 = ComplaintRouter(out, model_file="model_fp32.onnx")
    r8 = ComplaintRouter(out, model_file="model.onnx")

    int8_logits = r8.logits(texts)
    temperature = fit_temperature(int8_logits, labels)
    int8_probs = softmax(int8_logits, temperature)
    routing = choose_threshold(int8_probs.max(1), int8_probs.argmax(1) == labels, target_precision)

    config_path = out / "router_config.json"
    config = json.loads(config_path.read_text())
    config.update({"temperature": temperature, "threshold": routing.threshold,
                   "target_precision": target_precision})
    config_path.write_text(json.dumps(config, indent=2))

    check_df = load_split(data, "val", limit=n) if n else df.iloc[0:0]
    check_texts = check_df["text"].tolist()
    check_labels = check_df["label_id"].to_numpy()
    report = {
        "n": len(check_texts),
        "int8_calibration": {
            "n": len(texts),
            "temperature": temperature,
            "threshold": routing.threshold,
            "target_precision": target_precision,
            "auto_coverage": routing.coverage,
            "auto_precision": routing.precision if routing.n_auto else None,
            "n_auto": routing.n_auto,
            "target_met": routing.n_auto > 0 and routing.precision >= target_precision,
        },
        "size_mb_fp32": (out / "model_fp32.onnx").stat().st_size / 1e6,
        "size_mb_int8": (out / "model.onnx").stat().st_size / 1e6,
    }
    if check_texts:
        l32, l8 = r32.logits(check_texts), r8.logits(check_texts)
        tok = AutoTokenizer.from_pretrained(run / "final")
        model = AutoModelForSequenceClassification.from_pretrained(run / "final").eval()
        lt = []
        with torch.no_grad():
            for i in range(0, len(check_texts), 32):
                enc = tok(check_texts[i:i + 32], truncation=True, max_length=r32.max_length, padding=True,
                          return_tensors="pt")
                lt.append(model(**enc).logits.float().numpy())
        lt = np.concatenate(lt)
        report.update({
            "fp32_vs_torch_max_abs_diff": float(np.abs(l32 - lt).max()),
            "fp32_vs_torch_argmax_agreement": float((l32.argmax(1) == lt.argmax(1)).mean()),
            "int8_vs_fp32_argmax_agreement": float((l8.argmax(1) == l32.argmax(1)).mean()),
            "accuracy_torch": float((lt.argmax(1) == check_labels).mean()),
            "accuracy_fp32": float((l32.argmax(1) == check_labels).mean()),
            "accuracy_int8": float((l8.argmax(1) == check_labels).mean()),
        })
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("models/router"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--check-n", type=int, default=1000,
                    help="validation complaints for export comparisons (0 = skip comparisons)")
    ap.add_argument("--calib-n", type=int, default=10000,
                    help="validation complaints for int8 temperature/threshold calibration (0 = all)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--drop-fp32", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = write_config(args.run, args.out)
    fp32 = export(args.run, args.out, args.opset)
    quantize(fp32, args.out / "model.onnx")
    report = check(args.run, args.out, args.data, args.check_n, cfg["target_precision"], args.calib_n)
    cfg = json.loads((args.out / "router_config.json").read_text())
    print(f"exported {cfg['base_model']} -> {args.out} (T={cfg['temperature']:.3f}, threshold={cfg['threshold']:.3f})")
    print(json.dumps(report, indent=2))
    if args.drop_fp32:
        fp32.unlink()
    shutil.copy(args.run / "metrics.json", args.out / "metrics.json")


if __name__ == "__main__":
    main()
