"""Clean, de-duplicate and split the CFPB complaints by time.

    python -m complaintrouter.data.prepare --input data/raw/complaints.csv.zip --out data/processed

Steps:
  1. Keep complaints with a narrative, received on or after --start-date, whose product
     maps to one of the 11 teams (see complaintrouter.labels).
  2. Remove duplicate texts across the whole dataset, keeping the earliest complaint, so a
     text seen in training cannot reappear in validation or test.
  3. Split by time: train 2017-2023, validation 2024, test 2025-2026, and sample
     --train-size / --val-size / --test-size complaints from each.

The full CSV does not fit in memory, so it is read twice in chunks: pass 1 keeps only ids,
dates, labels and text hashes; pass 2 reads the texts of the sampled complaints.
Run it as a CPU Slurm job (slurm/prepare_data.sh), not in the 6 GB notebook.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from complaintrouter.labels import LABELS, map_product
from complaintrouter.text import clean_text, dedup_key

COLS = {
    "id": "Complaint ID",
    "date": "Date received",
    "product": "Product",
    "sub_product": "Sub-product",
    "issue": "Issue",
    "text": "Consumer complaint narrative",
}

SPLITS = {
    "train": ("2017-04-24", "2023-12-31"),
    "val": ("2024-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2026-12-31"),
}


def _read_chunks(path: Path, usecols: list[str], chunksize: int):
    return pd.read_csv(path, usecols=usecols, dtype=str, chunksize=chunksize,
                       keep_default_na=False, na_values=[""])


def scan(path: Path, start_date: str, min_chars: int, chunksize: int) -> pd.DataFrame:
    """Pass 1: metadata and a dedup hash for every usable complaint."""
    parts = []
    usecols = list(COLS.values())
    seen = 0
    for chunk in _read_chunks(path, usecols, chunksize):
        seen += len(chunk)
        chunk = chunk.rename(columns={v: k for k, v in COLS.items()})
        chunk = chunk.dropna(subset=["text", "product", "date", "id"])
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(start_date)]
        if chunk.empty:
            continue
        chunk["label"] = [map_product(p, s) for p, s in zip(chunk["product"], chunk["sub_product"])]
        chunk = chunk.dropna(subset=["label"])
        texts = chunk["text"].map(clean_text)
        chunk = chunk[texts.str.len() >= min_chars]
        texts = texts[chunk.index]
        chunk["key"] = texts.map(dedup_key)
        parts.append(chunk[["id", "date", "label", "issue", "key"]])
        print(f"scanned {seen:,} rows", flush=True)
    if not parts:
        raise SystemExit("no usable complaints found; check --input and column names")
    return pd.concat(parts, ignore_index=True)


def deduplicate(meta: pd.DataFrame) -> pd.DataFrame:
    """Keep the earliest complaint for each normalised text."""
    meta = meta.sort_values(["date", "id"], kind="stable")
    return meta.drop_duplicates("key", keep="first")


def split_and_sample(meta: pd.DataFrame, sizes: dict[str, int], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    picked = []
    for split, (lo, hi) in SPLITS.items():
        part = meta[(meta["date"] >= lo) & (meta["date"] < pd.Timestamp(hi) + pd.Timedelta(days=1))]
        n = sizes[split]
        if 0 < n < len(part):
            part = part.iloc[np.sort(rng.choice(len(part), size=n, replace=False))]
        picked.append(part.assign(split=split))
        print(f"{split}: {len(part):,} complaints ({lo} .. {hi})")
    return pd.concat(picked, ignore_index=True)


def attach_texts(path: Path, selected: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    """Pass 2: read the narratives of the selected complaints."""
    wanted = set(selected["id"])
    texts: dict[str, str] = {}
    for chunk in _read_chunks(path, [COLS["id"], COLS["text"]], chunksize):
        chunk = chunk[chunk[COLS["id"]].isin(wanted)]
        texts.update(zip(chunk[COLS["id"]], chunk[COLS["text"]].map(clean_text)))
    out = selected.assign(text=selected["id"].map(texts))
    return out.dropna(subset=["text"])


def prepare(input_path: Path, out_dir: Path, sizes: dict[str, int], start_date: str = "2017-04-24",
            min_chars: int = 30, seed: int = 13, chunksize: int = 200_000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = scan(input_path, start_date, min_chars, chunksize)
    n_scanned = len(meta)
    meta = deduplicate(meta)
    print(f"{n_scanned:,} usable complaints, {n_scanned - len(meta):,} duplicates removed")
    selected = split_and_sample(meta, sizes, seed)
    data = attach_texts(input_path, selected, chunksize)

    stats: dict = {"usable": n_scanned, "after_dedup": len(meta), "labels": LABELS, "splits": {}}
    for split in SPLITS:
        part = data[data["split"] == split].drop(columns=["split", "key"]).reset_index(drop=True)
        part["date"] = part["date"].dt.strftime("%Y-%m-%d")
        part.to_parquet(out_dir / f"{split}.parquet", index=False)
        stats["splits"][split] = {
            "n": len(part),
            "label_counts": part["label"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v["n"] for k, v in stats["splits"].items()}))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="complaints.csv or complaints.csv.zip")
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--train-size", type=int, default=300_000, help="0 = keep all")
    ap.add_argument("--val-size", type=int, default=50_000)
    ap.add_argument("--test-size", type=int, default=50_000)
    ap.add_argument("--start-date", default="2017-04-24", help="first day of the current CFPB product taxonomy")
    ap.add_argument("--min-chars", type=int, default=30)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--chunksize", type=int, default=200_000)
    args = ap.parse_args()
    prepare(args.input, args.out, {"train": args.train_size, "val": args.val_size, "test": args.test_size},
            args.start_date, args.min_chars, args.seed, args.chunksize)


if __name__ == "__main__":
    main()
