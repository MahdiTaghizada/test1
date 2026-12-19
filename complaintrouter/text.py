"""Text cleaning shared by training and serving, so both see the same input."""
from __future__ import annotations

import hashlib
import re

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_REDACTION = re.compile(r"\bx{2,}\b")


def clean_text(text: str) -> str:
    """Normalise whitespace. Model input keeps case, punctuation and CFPB 'XXXX' redactions."""
    return _WS.sub(" ", text).strip()


def dedup_key(text: str) -> str:
    """A hash that is equal for texts differing only in case, spacing, punctuation or redactions."""
    t = _REDACTION.sub(" ", text.lower())
    t = _NON_ALNUM.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).hexdigest()
