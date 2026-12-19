import pandas as pd

from complaintrouter.data.prepare import prepare
from complaintrouter.text import dedup_key


def test_dedup_key_ignores_case_spacing_punctuation_and_redactions():
    assert dedup_key("Charged  TWICE on XX/XX/2020!") == dedup_key("charged twice on xx/xx/2020")
    assert dedup_key("charged twice") != dedup_key("charged once")


def test_prepare_splits_by_time_and_removes_duplicates(cfpb_csv, tmp_path):
    out = tmp_path / "processed"
    stats = prepare(cfpb_csv, out, {"train": 0, "val": 0, "test": 0}, chunksize=97)
    train, val, test = (pd.read_parquet(out / f"{s}.parquet") for s in ("train", "val", "test"))

    assert train["date"].min() >= "2017-04-24" and train["date"].max() <= "2023-12-31"
    assert val["date"].str.startswith("2024").all()
    assert test["date"].min() >= "2025-01-01"

    ids = set(train["id"]) | set(val["id"]) | set(test["id"])
    assert "1" in ids and "2" not in ids  # later duplicate removed, earliest kept
    assert not {"3", "4", "5"} & ids  # empty, too short, unmapped
    assert len(ids) == len(train) + len(val) + len(test)

    assert set(train["label"]) >= {"credit_card", "prepaid_card", "mortgage", "debt_collection"}
    assert stats["splits"]["val"]["n"] == len(val)
    assert not train["text"].isna().any()


def test_prepare_samples_requested_sizes(cfpb_csv, tmp_path):
    prepare(cfpb_csv, tmp_path / "p", {"train": 100, "val": 20, "test": 30}, chunksize=500)
    assert len(pd.read_parquet(tmp_path / "p" / "train.parquet")) == 100
    assert len(pd.read_parquet(tmp_path / "p" / "val.parquet")) == 20
    assert len(pd.read_parquet(tmp_path / "p" / "test.parquet")) == 30
