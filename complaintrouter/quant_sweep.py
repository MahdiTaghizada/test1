"""Try several int8 quantisation settings on an exported fp32 model and compare them with fp32.

    python -m complaintrouter.quant_sweep --model-dir models/router --n 300

Needs <model-dir>/model_fp32.onnx, tokenizer.json and router_config.json (from export_onnx).
Writes each variant to <model-dir>/sweep/<name>.onnx and prints a table of accuracy and
argmax agreement with fp32 on n validation complaints, so the setting for export_onnx.quantize
can be chosen from evidence. Delete the sweep folder afterwards.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from complaintrouter.inference import ComplaintRouter
from complaintrouter.io import load_split


def head_matmuls(model_path: Path) -> list[str]:
    """MatMul/Gemm nodes of the classification head (after the last encoder layer)."""
    graph = onnx.load(str(model_path), load_external_data=False).graph
    return [n.name for n in graph.node if n.op_type in ("MatMul", "Gemm")
            and ("head" in n.name or "classifier" in n.name)]


def variants(fp32: Path) -> dict[str, dict]:
    head = head_matmuls(fp32)
    print(f"head MatMul/Gemm nodes: {head}")
    return {
        "per_tensor_matmul": dict(per_channel=False, op_types_to_quantize=["MatMul"]),
        "per_tensor_matmul_reduce": dict(per_channel=False, reduce_range=True, op_types_to_quantize=["MatMul"]),
        "per_tensor_matmul_nohead": dict(per_channel=False, op_types_to_quantize=["MatMul"], nodes_to_exclude=head),
        "per_channel_matmul": dict(per_channel=True, op_types_to_quantize=["MatMul"]),
        "per_channel_matmul_reduce": dict(per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul"]),
        "per_tensor_all": dict(per_channel=False),  # the original setting, for reference
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=Path("models/router"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--only", nargs="*", help="run only these variant names")
    args = ap.parse_args()

    fp32 = args.model_dir / "model_fp32.onnx"
    df = load_split(args.data, "val", limit=args.n)
    texts, labels = df["text"].tolist(), df["label_id"].to_numpy()
    ref = ComplaintRouter(args.model_dir, model_file="model_fp32.onnx").logits(texts)
    print(f"fp32: accuracy {(ref.argmax(1) == labels).mean():.3f} on {len(texts)} val complaints", flush=True)

    sweep = args.model_dir / "sweep"
    sweep.mkdir(exist_ok=True)
    rows = []
    for name, kwargs in variants(fp32).items():
        if args.only and name not in args.only:
            continue
        path = sweep / f"{name}.onnx"
        t0 = time.time()
        try:
            quantize_dynamic(str(fp32), str(path), weight_type=QuantType.QInt8, **kwargs)
            logits = ComplaintRouter(args.model_dir, model_file=f"sweep/{name}.onnx").logits(texts)
        except Exception as e:  # keep going: a failing variant is a result too
            print(f"{name}: failed: {e}", flush=True)
            rows.append({"variant": name, "error": str(e)})
            continue
        row = {
            "variant": name,
            "accuracy": float((logits.argmax(1) == labels).mean()),
            "agreement_with_fp32": float((logits.argmax(1) == ref.argmax(1)).mean()),
            "max_abs_logit_diff": float(np.abs(logits - ref).max()),
            "size_mb": path.stat().st_size / 1e6,
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    (args.model_dir / "quant_sweep.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{'variant':28} {'acc':>6} {'agree':>6} {'size MB':>8}")
    for r in rows:
        if "error" in r:
            print(f"{r['variant']:28} failed")
        else:
            print(f"{r['variant']:28} {r['accuracy']:6.3f} {r['agreement_with_fp32']:6.3f} {r['size_mb']:8.0f}")


if __name__ == "__main__":
    main()
