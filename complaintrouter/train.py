"""Fine-tune DistilBERT or ModernBERT to predict the product team.

    python -m complaintrouter.train --model distilbert-base-uncased --run runs/distilbert --max-length 256
    python -m complaintrouter.train --model answerdotai/ModernBERT-base --run runs/modernbert --max-length 512

Runs on one 20 GB slice as a Slurm job (slurm/train_*.sh). It trains in bf16 with PyTorch's
SDPA attention, saves checkpoints every --save-steps, and resumes from the last checkpoint in
--run automatically, so a job stopped at the 8 h limit can be resubmitted unchanged.
At the end it saves the best model to <run>/final and val/test logits for evaluation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from complaintrouter.io import load_split, save_predictions
from complaintrouter.labels import ID2LABEL, LABEL2ID, LABELS
from complaintrouter.repredict import predict_logits


class WeightedTrainer(Trainer):
    """Trainer with optional class-weighted cross-entropy (an ablation for the imbalanced classes)."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.class_weights is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits.float(), labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.asarray(logits).argmax(-1)
    return {"macro_f1": f1_score(labels, pred, average="macro"), "accuracy": accuracy_score(labels, pred)}


def to_dataset(df, tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["label_id"].tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                  batched=True, batch_size=2000, remove_columns=["text"], desc="tokenize")


def load_model(name: str):
    kwargs = dict(num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    try:
        return AutoModelForSequenceClassification.from_pretrained(name, attn_implementation="sdpa", **kwargs)
    except (ValueError, ImportError):
        return AutoModelForSequenceClassification.from_pretrained(name, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--class-weights", action="store_true", help="inverse-sqrt-frequency weighted loss")
    ap.add_argument("--train-limit", type=int, default=None, help="subsample training set (ablation/smoke test)")
    ap.add_argument("--eval-limit", type=int, default=10_000, help="validation subset used during training")
    ap.add_argument("--eval-steps", type=int, default=2000)
    ap.add_argument("--save-steps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    set_seed(args.seed)
    args.run.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"cuda={torch.cuda.is_available()} bf16={use_bf16} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_df = load_split(args.data, "train", args.train_limit)
    val_df = load_split(args.data, "val")
    test_df = load_split(args.data, "test")
    train_ds = to_dataset(train_df, tokenizer, args.max_length)
    val_ds = to_dataset(val_df, tokenizer, args.max_length)
    eval_ds = val_ds.shuffle(seed=0).select(range(min(args.eval_limit, len(val_ds))))

    class_weights = None
    if args.class_weights:
        counts = np.bincount(train_df["label_id"], minlength=len(LABELS)).astype(np.float64)
        w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        class_weights = torch.tensor(w / w.mean(), dtype=torch.float32)

    model = load_model(args.model)
    targs = TrainingArguments(
        output_dir=str(args.run / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="linear",
        bf16=use_bf16,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=100,
        group_by_length=True,
        dataloader_num_workers=args.workers,
        report_to="none",
        seed=args.seed,
    )
    trainer = WeightedTrainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer, compute_metrics=compute_metrics, class_weights=class_weights,
    )

    last = get_last_checkpoint(targs.output_dir) if Path(targs.output_dir).exists() else None
    if last:
        print(f"resuming from {last}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    train_s = time.time() - t0

    final = args.run / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))
    (final / "router_train.json").write_text(json.dumps({"max_length": args.max_length, "base_model": args.model}))

    summary = {"model": args.model, "train_size": len(train_df), "train_seconds_this_job": train_s,
               "peak_gpu_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None,
               "args": vars(args)}
    # Not trainer.predict: with group_by_length it can return rows out of split order.
    for split, df in (("val", val_df), ("test", test_df)):
        logits = predict_logits(trainer.model, tokenizer, df["text"].tolist(), args.max_length,
                                args.batch_size * 2)
        save_predictions(args.run, split, logits, df["label_id"].to_numpy(), df["id"].to_numpy())
        summary[split] = compute_metrics((logits, df["label_id"].to_numpy()))
        print(f"{split}: {summary[split]}")
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
