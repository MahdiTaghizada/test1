"""Reading the processed splits and saving model predictions in one shared format.

Every model (baseline, DistilBERT, ModernBERT, ONNX) writes
runs/<name>/predictions_<split>.npz with `logits` (n, 11) and `labels` (n,), so
complaintrouter.evaluate can compare them all the same way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from complaintrouter.labels import LABEL2ID


def load_split(data_dir: Path, split: str, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_parquet(Path(data_dir) / f"{split}.parquet")
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=0).reset_index(drop=True)
    df["label_id"] = df["label"].map(LABEL2ID).astype(int)
    return df


def save_predictions(run_dir: Path, split: str, logits: np.ndarray, labels: np.ndarray,
                     ids: np.ndarray | None = None) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"predictions_{split}.npz"
    extra = {"ids": np.asarray(ids).astype(str)} if ids is not None else {}
    np.savez_compressed(path, logits=np.asarray(logits, dtype=np.float32),
                        labels=np.asarray(labels, dtype=np.int64), **extra)
    return path


def load_predictions(run_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(run_dir) / f"predictions_{split}.npz") as f:
        return f["logits"].astype(np.float64), f["labels"]
