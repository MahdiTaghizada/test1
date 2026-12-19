"""Streamlit page for complaint-handling staff.

    streamlit run app/streamlit_app.py

Uses the API at $API_URL when set (docker compose sets it), otherwise loads the
ONNX model from $MODEL_DIR (default models/router) in-process.
"""
from __future__ import annotations

import os

import streamlit as st

API_URL = os.environ.get("API_URL")
MODEL_DIR = os.environ.get("MODEL_DIR", "models/router")

EXAMPLES = {
    "Duplicate card charge": "I was charged twice for the same purchase on my credit card. I disputed the second "
                             "charge with the bank but they said the dispute was denied and added interest.",
    "Debt collector calls": "A collection agency keeps calling me at work about a medical debt that I already "
                            "paid. They threatened to report it to the credit bureaus if I do not pay again.",
    "Mortgage escrow": "My mortgage servicer increased my monthly payment because of an escrow shortage, but my "
                       "property taxes did not change. They will not explain the calculation.",
    "Credit report error": "There is an account on my credit report that does not belong to me. I disputed it "
                           "with the bureau twice and it is still there.",
}


@st.cache_resource
def local_router():
    from complaintrouter.inference import ComplaintRouter
    return ComplaintRouter(MODEL_DIR)


def route(text: str) -> dict:
    if API_URL:
        import requests
        resp = requests.post(f"{API_URL.rstrip('/')}/route", json={"text": text}, timeout=30)
        resp.raise_for_status()
        return resp.json()
    return local_router().route([text])[0]


st.set_page_config(page_title="ComplaintRouter", page_icon="📨", layout="centered")
st.title("ComplaintRouter")
st.caption("Reads a customer complaint and predicts the product team. Confident predictions are routed "
           "automatically; the rest go to a person.")

example = st.selectbox("Load an example", ["—"] + list(EXAMPLES))
text = st.text_area("Complaint text", value=EXAMPLES.get(example, ""), height=200)

if st.button("Route complaint", type="primary", disabled=not text.strip()):
    try:
        res = route(text)
    except Exception as exc:
        st.error(f"Routing failed: {exc}")
        st.stop()
    if res["decision"] == "auto":
        st.success(f"**Routed automatically to {res['team']}**")
    else:
        st.warning(f"**Needs a person to decide.** Best guess: {res['team']}")
    st.metric("Calibrated confidence", f"{res['confidence']:.1%}",
              help=f"Auto-routing threshold: {res['threshold']:.1%}")
    st.progress(min(max(res["confidence"], 0.0), 1.0))
    st.subheader("Top candidates")
    for c in res["top"]:
        st.write(f"{c['team']} — {c['probability']:.1%}")
    if res.get("latency_ms") is not None:
        st.caption(f"Model latency: {res['latency_ms']:.0f} ms")
