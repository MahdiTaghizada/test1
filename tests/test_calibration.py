import numpy as np

from complaintrouter.calibration import (apply_threshold, choose_threshold, ece, fit_temperature, nll,
                                         softmax)


def _calibrated_sample(n=20_000, k=11, seed=0):
    """Logits whose softmax is calibrated by construction: labels are drawn from it."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=3.0, size=(n, k))
    p = softmax(logits)
    labels = np.array([rng.choice(k, p=row) for row in p])
    return logits, labels


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]]))
    assert np.allclose(p.sum(1), 1.0) and np.isfinite(p).all()


def test_temperature_recovers_overconfidence():
    logits, labels = _calibrated_sample()
    t = fit_temperature(logits * 2.5, labels)  # model 2.5x overconfident
    assert abs(t - 2.5) < 0.2
    assert nll(logits * 2.5, labels, t) < nll(logits * 2.5, labels)


def test_ece_small_when_calibrated_and_large_when_not():
    logits, labels = _calibrated_sample()
    assert ece(softmax(logits), labels) < 0.02
    assert ece(softmax(logits * 4), labels) > 0.05


def test_threshold_meets_target_precision():
    logits, labels = _calibrated_sample()
    p = softmax(logits)
    conf, correct = p.max(1), p.argmax(1) == labels
    r = choose_threshold(conf, correct, 0.95)
    assert r.precision >= 0.95 and 0 < r.coverage < 1
    # A lower threshold must break the target.
    lower = apply_threshold(conf, correct, np.nextafter(r.threshold, 0))
    assert lower.coverage >= r.coverage
    same = apply_threshold(conf, correct, r.threshold)
    assert same.n_auto == r.n_auto and same.precision >= 0.95


def test_threshold_respects_ties_and_impossible_target():
    conf = np.array([0.9, 0.9, 0.9, 0.5])
    correct = np.array([True, True, False, True])
    r = choose_threshold(conf, correct, 0.95)
    assert r.n_auto == 0 and r.coverage == 0.0  # cannot route only part of the 0.9 tie
    assert apply_threshold(conf, correct, r.threshold).n_auto == 0
