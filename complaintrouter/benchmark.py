"""Measure the exported router on CPU: latency, size, memory, and test quality of the int8 model.

    python -m complaintrouter.benchmark --model-dir models/router --data data/processed --threads 1

Latency is per complaint at batch size 1 (the way the API serves single requests).
Target from the proposal: under 100 ms per complaint.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from complaintrouter.calibration import apply_threshold, ece, softmax
from complaintrouter.evaluate import macro_f1
from complaintrouter.inference import ComplaintRouter
from complaintrouter.io import load_split


def rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=Path("models/router"))
    ap.add_argument("--model-file", default="model.onnx")
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--latency-n", type=int, default=300)
    ap.add_argument("--quality-n", type=int, default=0, help="test complaints for quality check (0 = all)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--target-ms", type=float, default=100.0)
    args = ap.parse_args()

    mem_before = rss_mb()
    router = ComplaintRouter(args.model_dir, args.model_file, threads=args.threads)
    mem_loaded = rss_mb()
    test = load_split(args.data, "test", limit=args.quality_n or None)
    texts = test["text"].tolist()

    for t in texts[:10]:  # warm-up
        router.logits([t])
    lat = []
    for t in texts[:args.latency_n]:
        t0 = time.perf_counter()
        router.route([t])
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)

    logits = router.logits(texts, batch_size=32)
    labels = test["label_id"].to_numpy()
    probs = softmax(logits, router.temperature)
    routing = apply_threshold(probs.max(1), probs.argmax(1) == labels, router.threshold)
    report = {
        "model_file": args.model_file,
        "threads": args.threads,
        "size_mb": (args.model_dir / args.model_file).stat().st_size / 1e6,
        "rss_mb_model_loaded": mem_loaded,
        "rss_mb_model_only": (mem_loaded - mem_before) if mem_before and mem_loaded else None,
        "rss_mb_peak_after_run": rss_mb(),
        "latency_ms": {"mean": float(lat.mean()), "p50": float(np.percentile(lat, 50)),
                       "p95": float(np.percentile(lat, 95)), "max": float(lat.max()), "n": int(len(lat))},
        "meets_latency_target": bool(np.percentile(lat, 50) < args.target_ms),
        "test": {"n": len(texts), "macro_f1": macro_f1(labels, probs.argmax(1)),
                 "ece": ece(probs, labels), "auto_coverage": routing.coverage, "auto_precision": routing.precision},
    }
    (args.model_dir / f"benchmark_{Path(args.model_file).stem}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
