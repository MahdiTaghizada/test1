"""ComplaintRouter on a tiny hand-built ONNX bundle (same file layout as export_onnx writes)."""
import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from complaintrouter.inference import ComplaintRouter  # noqa: E402
from complaintrouter.labels import DISPLAY_NAMES, LABELS  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "card", "mortgage", "escrow", "charged", "debt", "collector"]


def build_bundle(path, threshold=0.6):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path / "tokenizer.json"))

    # logits = sum_t mask_t * E[ids_t]: each keyword pushes one class.
    emb = np.zeros((len(VOCAB), len(LABELS)), dtype=np.float32)
    emb[VOCAB.index("card"), LABELS.index("credit_card")] = 4
    emb[VOCAB.index("charged"), LABELS.index("credit_card")] = 2
    emb[VOCAB.index("mortgage"), LABELS.index("mortgage")] = 4
    emb[VOCAB.index("escrow"), LABELS.index("mortgage")] = 2
    emb[VOCAB.index("debt"), LABELS.index("debt_collection")] = 1
    emb[VOCAB.index("collector"), LABELS.index("debt_collection")] = 1
    nodes = [
        helper.make_node("Gather", ["E", "input_ids"], ["g"]),
        helper.make_node("Cast", ["attention_mask"], ["m"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["m", "axes"], ["m3"]),
        helper.make_node("Mul", ["g", "m3"], ["gm"]),
        helper.make_node("ReduceSum", ["gm", "axis1"], ["logits"], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", len(LABELS)])],
        [numpy_helper.from_array(emb, "E"), numpy_helper.from_array(np.array([2], dtype=np.int64), "axes"),
         numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path / "model.onnx"))
    (path / "router_config.json").write_text(json.dumps({
        "labels": LABELS, "display_names": DISPLAY_NAMES, "max_length": 4, "base_model": "tiny",
        "pad_token": "[PAD]", "pad_token_id": 0, "temperature": 1.0, "threshold": threshold}))
    return path


@pytest.fixture
def bundle(tmp_path):
    return build_bundle(tmp_path)


def test_route_decisions(bundle):
    r = ComplaintRouter(bundle, threads=1)
    out = r.route(["My CARD was charged", "debt collector", "mortgage escrow"])
    assert [o["label"] for o in out] == ["credit_card", "debt_collection", "mortgage"]
    assert out[0]["decision"] == "auto" and out[0]["confidence"] > 0.95
    assert out[1]["decision"] == "human"  # weak evidence -> low confidence
    assert out[0]["team"] == DISPLAY_NAMES["credit_card"] and len(out[0]["top"]) == 3


def test_padding_and_truncation(bundle):
    r = ComplaintRouter(bundle)
    # max_length=4: "card" after 4 tokens is cut off; padding must not change a short text's logits.
    assert r.route(["escrow x y z card card card"])[0]["label"] == "mortgage"
    alone = r.logits(["card"])
    padded = r.logits(["card", "mortgage escrow mortgage escrow"])[:1]
    assert np.allclose(alone, padded)


def test_api_with_real_router(bundle, monkeypatch):
    from fastapi.testclient import TestClient

    from complaintrouter import api
    monkeypatch.setenv("MODEL_DIR", str(bundle))
    monkeypatch.setitem(api.state, "router", None)
    with TestClient(api.app) as c:
        assert c.get("/health").json()["base_model"] == "tiny"
        assert c.post("/route", json={"text": "mortgage escrow"}).json()["label"] == "mortgage"
