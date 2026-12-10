"""Semantic near-duplicate grouping.

Exact dedup and template keys both fail against thesaurus-substituted spam:

    UCI      : "our mobile number has won £5000 ... or ring the claims hot line"
    Mendeley : "our mobile number experience advance £5000 ... or environ the
                claims hot line"

These share no normalised text and no template key, so a grouped split happily
puts one in train and the other in test. Measured on this corpus, 51.8% of test
rows had a train neighbour at cosine >= 0.70 before this module existed.

Threshold chosen by inspection: at 0.70 every sampled pair is the same message;
at 0.60 unrelated short messages start merging.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

THRESHOLD = 0.70
CHUNK = 512


def _vectorise(texts: pd.Series) -> sparse.csr_matrix:
    v = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
    )
    return v.fit_transform(texts)


def neighbour_pairs(texts: pd.Series, threshold: float = THRESHOLD) -> list[tuple[int, int]]:
    """All index pairs with cosine similarity >= threshold (chunked, memory-safe)."""
    X = _vectorise(texts)  # L2-normalised, so dot product == cosine
    n = X.shape[0]
    pairs: list[tuple[int, int]] = []
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        S = (X[start:stop] @ X.T).tocoo()
        for i, j, v in zip(S.row, S.col, S.data):
            gi = start + i
            if gi < j and v >= threshold:  # upper triangle only
                pairs.append((gi, int(j)))
    return pairs


class _DSU:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def semantic_groups(texts: pd.Series, threshold: float = THRESHOLD) -> np.ndarray:
    """Connected components over the >= threshold similarity graph.

    Returns one group id per row. Use as the `groups` argument to a grouped
    split so that paraphrase families stay on one side.
    """
    n = len(texts)
    dsu = _DSU(n)
    for a, b in neighbour_pairs(texts, threshold):
        dsu.union(a, b)
    roots = np.array([dsu.find(i) for i in range(n)])
    _, compact = np.unique(roots, return_inverse=True)
    return compact


def max_neighbour_similarity(
    train_texts: pd.Series, test_texts: pd.Series
) -> np.ndarray:
    """For each test row, its highest cosine similarity to any train row."""
    v = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
    )
    Xtr = v.fit_transform(train_texts)
    Xte = v.transform(test_texts)
    out = np.zeros(Xte.shape[0], dtype=float)
    for start in range(0, Xte.shape[0], CHUNK):
        stop = min(start + CHUNK, Xte.shape[0])
        S = Xte[start:stop] @ Xtr.T
        out[start:stop] = np.asarray(S.max(axis=1).todense()).ravel()
    return out
