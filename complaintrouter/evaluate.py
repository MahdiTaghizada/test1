"""Evaluate and compare runs: macro-F1, calibration, automatic-routing share.

    python -m complaintrouter.evaluate runs/baseline runs/distilbert runs/modernbert --out reports
    python -m complaintrouter.evaluate --target-precision 0.9 --out reports/p90   # default runs

For each run it:
  * fits the temperature on validation logits (temperature scaling),
  * picks the lowest confidence threshold whose auto-routed validation complaints are
    >= --target-precision correct, and applies that threshold unchanged to test,
  * reports test macro-F1, accuracy, per-class F1, ECE before/after scaling, and the share
    of test complaints routed automatically with the precision they actually got.

It writes <run>/metrics.json (read by the ONNX export), plots, and reports/comparison.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from complaintrouter.calibration import (apply_threshold, choose_threshold, coverage_curve, ece, nll,
                                         fit_temperature, reliability_bins, softmax)
from complaintrouter.io import load_predictions
from complaintrouter.labels import LABELS


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 over the classes present in y_true.

    The class set comes from the labels only, so every model scored on the same split is
    averaged over the same classes. Predicting a class absent from y_true still costs
    precision of the classes it was taken from, but adds no extra 0 to the average.
    """
    return float(f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0))


def evaluate_run(run_dir: Path, target_precision: float = 0.95) -> dict:
    val_logits, val_labels = load_predictions(run_dir, "val")
    test_logits, test_labels = load_predictions(run_dir, "test")

    temperature = fit_temperature(val_logits, val_labels)
    val_p = softmax(val_logits, temperature)
    test_p_raw = softmax(test_logits)
    test_p = softmax(test_logits, temperature)

    val_correct = val_p.argmax(1) == val_labels
    routing_val = choose_threshold(val_p.max(1), val_correct, target_precision)
    test_pred = test_p.argmax(1)
    routing_test = apply_threshold(test_p.max(1), test_pred == test_labels, routing_val.threshold)

    per_class = f1_score(test_labels, test_pred, average=None, labels=range(len(LABELS)), zero_division=0)
    return {
        "run": str(run_dir),
        "temperature": temperature,
        "threshold": routing_val.threshold,
        "target_precision": target_precision,
        "val": {
            "macro_f1": macro_f1(val_labels, val_p.argmax(1)),
            "auto_coverage": routing_val.coverage,
            "auto_precision": routing_val.precision,
        },
        "test": {
            "n": int(len(test_labels)),
            "macro_f1": macro_f1(test_labels, test_pred),
            "accuracy": accuracy_score(test_labels, test_pred),
            "nll_raw": nll(test_logits, test_labels),
            "nll_calibrated": nll(test_logits, test_labels, temperature),
            "ece_raw": ece(test_p_raw, test_labels),
            "ece_calibrated": ece(test_p, test_labels),
            "auto_coverage": routing_test.coverage,
            "auto_precision": routing_test.precision,
            "per_class_f1": dict(zip(LABELS, map(float, per_class))),
        },
    }


def make_plots(run_dir: Path, metrics: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = Path(run_dir).name
    logits, labels = load_predictions(run_dir, "test")
    raw, cal = softmax(logits), softmax(logits, metrics["temperature"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    for probs, lab in ((raw, f"raw (ECE {metrics['test']['ece_raw']:.3f})"),
                       (cal, f"T={metrics['temperature']:.2f} (ECE {metrics['test']['ece_calibrated']:.3f})")):
        b = reliability_bins(probs, labels)
        ax.plot([x[0] for x in b], [x[1] for x in b], "o-", label=lab)
    ax.set(xlabel="confidence", ylabel="accuracy", title=f"{name}: reliability (test)")
    ax.legend()

    ax = axes[1]
    conf, cov, prec = coverage_curve(cal.max(1), cal.argmax(1) == labels)
    ax.plot(cov, prec)
    ax.axhline(metrics["target_precision"], ls="--", color="grey", lw=1)
    ax.axvline(metrics["test"]["auto_coverage"], ls=":", color="red", lw=1,
               label=f"val threshold -> {metrics['test']['auto_coverage']:.1%} auto")
    ax.set(xlabel="share routed automatically", ylabel="precision of routed", ylim=(0.5, 1.0),
           title=f"{name}: coverage vs precision (test)")
    ax.legend()

    ax = axes[2]
    cm = confusion_matrix(labels, cal.argmax(1), labels=range(len(LABELS)), normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xlabel="predicted", ylabel="true", title=f"{name}: confusion (row-normalised)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=130)
    plt.close(fig)


def comparison_table(results: list[dict]) -> str:
    head = ("| run | test macro-F1 | accuracy | ECE raw | ECE calibrated | T | auto-routed | "
            "precision of auto-routed |\n|---|---|---|---|---|---|---|---|\n")
    rows = []
    for r in results:
        t = r["test"]
        rows.append(f"| {Path(r['run']).name} | {t['macro_f1']:.4f} | {t['accuracy']:.4f} | {t['ece_raw']:.4f} | "
                    f"{t['ece_calibrated']:.4f} | {r['temperature']:.2f} | {t['auto_coverage']:.1%} | "
                    f"{t['auto_precision']:.4f} |")
    lines = [head + "\n".join(rows)]
    base = next((r for r in results if "baseline" in Path(r["run"]).name), None)
    if base and len(results) > 1:
        lines.append("\nMacro-F1 gain over baseline (target for ModernBERT: >= +3.0 points):\n")
        for r in results:
            if r is not base:
                gain = 100 * (r["test"]["macro_f1"] - base["test"]["macro_f1"])
                lines.append(f"- {Path(r['run']).name}: {gain:+.2f} points")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path,
                    default=[Path("runs/baseline"), Path("runs/distilbert"), Path("runs/modernbert")],
                    help="run folders (default: runs/baseline runs/distilbert runs/modernbert)")
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for run in args.runs:
        m = evaluate_run(run, args.target_precision)
        (run / "metrics.json").write_text(json.dumps(m, indent=2))
        if not args.no_plots:
            make_plots(run, m, args.out)
        results.append(m)
        t = m["test"]
        print(f"{run.name}: macro-F1 {t['macro_f1']:.4f}  ECE {t['ece_raw']:.4f}->{t['ece_calibrated']:.4f}  "
              f"auto {t['auto_coverage']:.1%} @ precision {t['auto_precision']:.4f}")
    table = comparison_table(results)
    (args.out / "comparison.md").write_text(table)
    (args.out / "comparison.json").write_text(json.dumps(results, indent=2))
    print("\n" + table)


if __name__ == "__main__":
    main()
