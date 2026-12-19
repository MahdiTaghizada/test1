import pytest
from fastapi.testclient import TestClient

from complaintrouter import api
from complaintrouter.labels import DISPLAY_NAMES, LABELS


class FakeRouter:
    labels = LABELS
    display_names = DISPLAY_NAMES
    threshold = 0.8
    config = {"base_model": "fake"}

    def route(self, texts, top_k=3):
        out = []
        for t in texts:
            conf = 0.95 if "card" in t else 0.4
            label = "credit_card" if "card" in t else "mortgage"
            out.append({"label": label, "team": DISPLAY_NAMES[label], "confidence": conf,
                        "decision": "auto" if conf >= self.threshold else "human", "threshold": self.threshold,
                        "top": [{"label": label, "team": DISPLAY_NAMES[label], "probability": conf}]})
        return out


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(api.state, "router", FakeRouter())
    monkeypatch.setitem(api.state, "error", None)
    with TestClient(api.app) as c:
        yield c


def test_health_and_labels(client):
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/labels").json()) == 11


def test_route_auto_and_human(client):
    r = client.post("/route", json={"text": "my credit card was charged twice"}).json()
    assert r["label"] == "credit_card" and r["decision"] == "auto" and r["latency_ms"] >= 0
    r = client.post("/route", json={"text": "escrow went up"}).json()
    assert r["decision"] == "human"


def test_batch_and_validation(client):
    r = client.post("/route/batch", json={"texts": ["card issue", "escrow"]})
    assert [x["decision"] for x in r.json()] == ["auto", "human"]
    assert client.post("/route", json={"text": ""}).status_code == 422
    assert client.post("/route", json={"text": "  "}).status_code == 422
    assert client.post("/route/batch", json={"texts": ["ok", "  "]}).status_code == 422


def test_503_without_model(monkeypatch):
    monkeypatch.setitem(api.state, "router", None)
    monkeypatch.setattr(api, "load_router", lambda: (_ for _ in ()).throw(FileNotFoundError("no model")))
    with TestClient(api.app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/route", json={"text": "hello"}).status_code == 503
