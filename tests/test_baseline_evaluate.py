import json

import numpy as np

from complaintrouter.baseline import TfidfLogReg
from complaintrouter.data.prepare import prepare
from complaintrouter.evaluate import comparison_table, evaluate_run, macro_f1, make_plots
from complaintrouter.io import load_split, save_predictions
from complaintrouter.labels import LABELS


def test_baseline_to_evaluation_end_to_end(cfpb_csv, tmp_path):
    data = tmp_path / "processed"
    prepare(cfpb_csv, data, {"train": 0, "val": 0, "test": 0})
    train = load_split(data, "train")
    model = TfidfLogReg(max_features=5000).fit(train["text"].tolist(), train["label_id"].to_numpy())

    run = tmp_path / "runs" / "baseline"
    for split in ("val", "test"):
        df = load_split(data, split)
        logits = model.logits(df["text"].tolist())
        assert logits.shape == (len(df), len(LABELS))
        save_predictions(run, split, logits, df["label_id"].to_numpy(), df["id"].to_numpy())

    m = evaluate_run(run)
    assert m["test"]["macro_f1"] > 0.8  # templates are easy to separate
    assert 0 < m["temperature"] < 20
    assert 0.0 <= m["test"]["auto_coverage"] <= 1.0
    json.dumps(m)  # serialisable
    make_plots(run, m, tmp_path)
    assert (tmp_path / "baseline.png").exists()
    assert "baseline" in comparison_table([m])


def test_comparison_reports_gain_over_baseline(tmp_path):
    rng = np.random.default_rng(0)
    labels = rng.integers(0, len(LABELS), 2000)
    results = []
    for name, noise in (("baseline", 3.0), ("modernbert", 1.0)):
        run = tmp_path / name
        for split in ("val", "test"):
            logits = rng.normal(scale=noise, size=(2000, len(LABELS)))
            logits[np.arange(2000), labels] += 3.0
            save_predictions(run, split, logits, labels)
        results.append(evaluate_run(run))
    table = comparison_table(results)
    assert "modernbert: +" in table


def test_macro_f1_uses_the_same_classes_for_every_model():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(y, np.array([0, 0, 1, 1])) == 1.0
    # Predicting class 4, absent from y, costs recall of class 1 but adds no 0 to the average.
    assert abs(macro_f1(y, np.array([0, 0, 1, 4])) - (1.0 + 2 / 3) / 2) < 1e-9
