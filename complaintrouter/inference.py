"""CPU inference with the exported ONNX model. Needs only onnxruntime, tokenizers and numpy.

    from complaintrouter.inference import ComplaintRouter
    router = ComplaintRouter("models/router")
    router.route(["I was charged twice on my credit card ..."])
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from complaintrouter.calibration import softmax
from complaintrouter.text import clean_text


class ComplaintRouter:
    def __init__(self, model_dir: str | Path, model_file: str = "model.onnx", threads: int | None = None,
                 threshold: float | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "router_config.json").read_text())
        self.labels: list[str] = self.config["labels"]
        self.display_names: dict[str, str] = self.config.get("display_names", {})
        self.max_length: int = int(self.config["max_length"])
        self.temperature: float = float(self.config.get("temperature", 1.0))
        self.threshold: float = float(threshold if threshold is not None else self.config.get("threshold", 1.0))

        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(pad_id=int(self.config.get("pad_token_id") or 0),
                                      pad_token=self.config.get("pad_token") or "[PAD]")

        opts = ort.SessionOptions()
        n = threads or int(os.environ.get("ROUTER_THREADS", "0")) or None
        if n:
            opts.intra_op_num_threads = n
            opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_dir / model_file), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def logits(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch([clean_text(t) for t in texts[i:i + batch_size]])
            feeds = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                     "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
            out.append(self.session.run(["logits"], feeds)[0])
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)), dtype=np.float32)

    def probabilities(self, texts: list[str]) -> np.ndarray:
        """Temperature-calibrated class probabilities."""
        return softmax(self.logits(texts), self.temperature)

    def route(self, texts: list[str], top_k: int = 3) -> list[dict]:
        probs = self.probabilities(texts)
        results = []
        for p in probs:
            order = np.argsort(-p)[:top_k]
            best = self.labels[order[0]]
            conf = float(p[order[0]])
            results.append({
                "label": best,
                "team": self.display_names.get(best, best),
                "confidence": conf,
                "decision": "auto" if conf >= self.threshold else "human",
                "threshold": self.threshold,
                "top": [{"label": self.labels[j], "team": self.display_names.get(self.labels[j], self.labels[j]),
                         "probability": float(p[j])} for j in order],
            })
        return results
