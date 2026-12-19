"""FastAPI service for the router.

    MODEL_DIR=models/router uvicorn complaintrouter.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from complaintrouter import __version__

MAX_CHARS = 20_000
MAX_BATCH = 64


class RouteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS, description="complaint narrative")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("complaint narrative must not be blank")
        return value


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)


class Candidate(BaseModel):
    label: str
    team: str
    probability: float


class RouteResponse(BaseModel):
    label: str
    team: str
    confidence: float
    decision: str  # "auto" or "human"
    threshold: float
    top: list[Candidate]
    latency_ms: float | None = None


state: dict = {"router": None, "error": None}


def load_router():
    from complaintrouter.inference import ComplaintRouter
    return ComplaintRouter(os.environ.get("MODEL_DIR", "models/router"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if state["router"] is None:
        try:
            state["router"] = load_router()
        except Exception as exc:  # keep serving /health so the failure is visible
            state["error"] = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title="ComplaintRouter", version=__version__, lifespan=lifespan)


def _router():
    if state["router"] is None:
        raise HTTPException(503, f"model not loaded: {state['error']}")
    return state["router"]


@app.get("/health")
def health():
    r = state["router"]
    if r is None:
        raise HTTPException(503, f"model not loaded: {state['error']}")
    return {"status": "ok" if r else "no_model", "version": __version__, "error": state["error"],
            "base_model": r.config.get("base_model") if r else None,
            "threshold": r.threshold if r else None}


@app.get("/labels")
def labels():
    r = _router()
    return [{"label": l, "team": r.display_names.get(l, l)} for l in r.labels]


@app.post("/route", response_model=RouteResponse)
def route(req: RouteRequest):
    r = _router()
    t0 = time.perf_counter()
    result = r.route([req.text])[0]
    result["latency_ms"] = (time.perf_counter() - t0) * 1000
    return result


@app.post("/route/batch", response_model=list[RouteResponse])
def route_batch(req: BatchRequest):
    if any(not t.strip() or len(t) > MAX_CHARS for t in req.texts):
        raise HTTPException(422, f"every text must be non-empty and at most {MAX_CHARS} characters")
    return _router().route(req.texts)
