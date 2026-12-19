"""Baseline: TF-IDF word and character n-grams with logistic regression.

    python -m complaintrouter.baseline --data data/processed --run runs/baseline

CPU only. Writes the fitted pipeline and val/test logits for complaintrouter.evaluate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from complaintrouter.io import load_split, save_predictions
from complaintrouter.labels import LABELS


class TfidfLogReg:
    def __init__(self, max_features: int = 300_000, char_features: int = 0, C: float = 4.0,
                 class_weight: str | None = None, max_iter: int = 1000):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, max_features=max_features,
                                    sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
        self.char = (TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                     max_features=char_features, sublinear_tf=True)
                     if char_features else None)
        self.clf = LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight)

    def _features(self, texts, fit: bool = False):
        f = self.word.fit_transform if fit else self.word.transform
        x = f(texts)
        if self.char is not None:
            g = self.char.fit_transform if fit else self.char.transform
            x = hstack([x, g(texts)]).tocsr()
        return x

    def fit(self, texts, labels):
        self.clf.fit(self._features(texts, fit=True), labels)
        return self

    def logits(self, texts) -> np.ndarray:
        """Log-probabilities over all 11 classes (zero-filled if a class was missing in training)."""
        lp = self.clf.predict_log_proba(self._features(texts))
        out = np.full((lp.shape[0], len(LABELS)), -1e4)
        out[:, self.clf.classes_] = lp
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--run", type=Path, default=Path("runs/baseline"))
    ap.add_argument("--max-features", type=int, default=300_000)
    ap.add_argument("--char-features", type=int, default=0, help="add char n-grams (ablation)")
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--class-weight", choices=["balanced"], default=None)
    ap.add_argument("--limit", type=int, default=None, help="use at most N training complaints")
    args = ap.parse_args()

    train = load_split(args.data, "train", args.limit)
    t0 = time.time()
    model = TfidfLogReg(args.max_features, args.char_features, args.C, args.class_weight)
    model.fit(train["text"].tolist(), train["label_id"].to_numpy())
    fit_s = time.time() - t0
    print(f"fitted on {len(train):,} complaints in {fit_s:.0f}s")

    args.run.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.run / "model.joblib")
    summary = {"model": "tfidf-logreg", "train_size": len(train), "fit_seconds": fit_s, "args": vars(args)}
    for split in ("val", "test"):
        df = load_split(args.data, split)
        logits = model.logits(df["text"].tolist())
        save_predictions(args.run, split, logits, df["label_id"].to_numpy(), df["id"].to_numpy())
        pred = logits.argmax(1)
        summary[split] = {"macro_f1": f1_score(df["label_id"], pred, average="macro"),
                          "accuracy": accuracy_score(df["label_id"], pred)}
        print(f"{split}: macro-F1 {summary[split]['macro_f1']:.4f}  acc {summary[split]['accuracy']:.4f}")
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    # Re-import under the package name so the model pickles as
    # complaintrouter.baseline.TfidfLogReg, not __main__.TfidfLogReg.
    from complaintrouter.baseline import main
    main()
