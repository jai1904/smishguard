"""Score text through the exported artifact - the weights actually on the phone.

Why this exists separately from `model.build()`: a pipeline refit from the same
recipe is NOT the shipped model. On the Australian evaluation set the refit
scores 88.6% and the artifact 92.4%, and they disagree on an AU probe. Anything
claiming to report "the shipped model" has to read `artifacts/model.json`.

`swift test` asserts this file and the sklearn pipeline agree to within 1e-9
across all 9,130 corpus rows, so one implementation stands for both. The
function is additionally checked against four values taken from that suite -
see `tests/test_shipped.py`.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from .model import VECTORIZER_PARAMS

ARTIFACT = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "model.json"
_CACHE: dict | None = None


def _load() -> dict:
    global _CACHE
    if _CACHE is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        m = json.loads(ARTIFACT.read_text())
        b = m["intercept"]
        _CACHE = {
            "vocab": m["vocabulary"],
            "idf": np.asarray(m["idf"], dtype=float),
            "coef": np.asarray(m["coef"], dtype=float).ravel(),
            "b": float(np.ravel(b)[0]) if isinstance(b, (list, tuple, np.ndarray)) else float(b),
            "analyze": TfidfVectorizer(**VECTORIZER_PARAMS).build_analyzer(),
        }
    return _CACHE


def score_shipped(texts) -> np.ndarray:
    """p(scam) for each text, as the on-device model computes it."""
    m = _load()
    vocab, idf, coef, b, analyze = m["vocab"], m["idf"], m["coef"], m["b"], m["analyze"]
    texts = list(texts)
    out = np.zeros(len(texts), dtype=float)
    for i, t in enumerate(texts):
        counts: dict[int, float] = {}
        for tok in analyze(t):
            j = vocab.get(tok)
            if j is not None:
                counts[j] = counts.get(j, 0.0) + 1.0
        if not counts:
            # No in-vocabulary token: the score is the intercept alone. This is
            # the floor an all-out-of-vocabulary message collapses to, which is
            # exactly what a homoglyph attack produces.
            out[i] = 1.0 / (1.0 + math.exp(-b))
            continue
        idxs = np.fromiter(counts.keys(), dtype=int)
        tf = 1.0 + np.log(np.fromiter(counts.values(), dtype=float))  # sublinear_tf
        v = tf * idf[idxs]
        nrm = float(np.linalg.norm(v))
        if nrm:
            v = v / nrm
        out[i] = 1.0 / (1.0 + math.exp(-(float(v @ coef[idxs]) + b)))
    return out


def oov_floor() -> float:
    """p(scam) for a message with no in-vocabulary token at all."""
    return 1.0 / (1.0 + math.exp(-_load()["b"]))
