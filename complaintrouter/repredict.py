"""Recompute val/test logits from a trained model, in the same row order as the split files.

    python -m complaintrouter.repredict runs/distilbert runs/modernbert

Trainer.predict can return rows in a different order when group_by_length is on, so logits
no longer line up with the labels. This plain loop keeps the order: it sorts by length only
to cut padding and writes every row back to its original position.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from complaintrouter.io import load_split, save_predictions


@torch.no_grad()
def predict_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int = 64) -> np.ndarray:
    device = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    model.eval()
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tokenizer([texts[j] for j in idx], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out[idx] = model(**enc).logits.float().cpu().numpy()
    return out


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    pred = logits.argmax(-1)
    return {"macro_f1": f1_score(labels, pred, average="macro"), "accuracy": accuracy_score(labels, pred)}


def repredict(run: Path, data: Path, batch_size: int) -> None:
    final = run / "final"
    max_length = json.loads((final / "router_train.json").read_text())["max_length"]
    tokenizer = AutoTokenizer.from_pretrained(final)
    model = AutoModelForSequenceClassification.from_pretrained(final)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for split in ("val", "test"):
        df = load_split(data, split)
        labels = df["label_id"].to_numpy()
        logits = predict_logits(model, tokenizer, df["text"].tolist(), max_length, batch_size)
        save_predictions(run, split, logits, labels, df["id"].to_numpy())
        summary[split] = metrics(logits, labels)
        print(f"{run.name} {split}: {summary[split]}", flush=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    for run in args.runs:
        repredict(run, args.data, args.batch_size)


if __name__ == "__main__":
    main()
