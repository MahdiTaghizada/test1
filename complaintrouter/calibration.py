"""Temperature scaling, calibration error and the auto-routing threshold.

All functions work on numpy arrays so the same code runs for the baseline, the
transformers and the ONNX model, with no torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find the temperature that minimises validation NLL (Guo et al., 2017)."""
    from scipy.optimize import minimize_scalar  # not needed at serving time

    res = minimize_scalar(lambda log_t: nll(logits, labels, float(np.exp(log_t))),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence, equal-width bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15):
    """Per-bin (mean confidence, accuracy, count) for a reliability diagram."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            out.append((float(conf[mask].mean()), float(correct[mask].mean()), int(mask.sum())))
    return out


@dataclass
class RoutingResult:
    threshold: float
    coverage: float  # share of complaints routed automatically
    precision: float  # accuracy among the automatically routed complaints
    n_auto: int


def coverage_curve(conf: np.ndarray, correct: np.ndarray):
    """Coverage and precision when routing the top-k most confident complaints, for every k."""
    order = np.argsort(-conf, kind="stable")
    hits = np.cumsum(correct[order])
    k = np.arange(1, len(conf) + 1)
    return conf[order], k / len(conf), hits / k


def choose_threshold(conf: np.ndarray, correct: np.ndarray, target_precision: float = 0.95,
                     min_auto: int = 1) -> RoutingResult:
    """Lowest confidence threshold whose auto-routed set still has >= target precision.

    Fit this on validation and apply the threshold unchanged to test.
    """
    sorted_conf, coverage, precision = coverage_curve(conf, correct)
    # Only cut between distinct confidence values: a threshold cannot split ties.
    is_cut = np.r_[sorted_conf[1:] < sorted_conf[:-1], True]
    ok = np.where(is_cut & (precision >= target_precision) & (np.arange(len(conf)) + 1 >= min_auto))[0]
    if len(ok) == 0:
        return RoutingResult(threshold=1.0 + 1e-9, coverage=0.0, precision=float("nan"), n_auto=0)
    i = ok[-1]
    return RoutingResult(float(sorted_conf[i]), float(coverage[i]), float(precision[i]), int(i + 1))


def apply_threshold(conf: np.ndarray, correct: np.ndarray, threshold: float) -> RoutingResult:
    auto = conf >= threshold
    n = int(auto.sum())
    prec = float(correct[auto].mean()) if n else float("nan")
    return RoutingResult(threshold, n / len(conf), prec, n)
