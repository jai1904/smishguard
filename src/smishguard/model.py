"""Single source of truth for the linear baseline.

Both `scripts/run_baseline.py` (evaluation) and `scripts/export_linear_model.py`
(deployment) build the pipeline here, so the shipped model has by construction
the same *configuration* as the one that was measured. It is not the same fitted
object: evaluation fits on the training split, the export refits on all
deduplicated data.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

SEED = 42

# Any change here must be mirrored in the Swift port under
# ios/SmishGuardCore/Sources/SmishGuardCore/: Analyzer.swift implements the
# tokenisation, n-gramming and accent stripping, LinearModel.swift the scoring.
# The exporter writes these params into model.json and LinearModel.swift refuses
# to load a model whose params disagree with what it implements.
VECTORIZER_PARAMS = dict(
    sublinear_tf=True,
    ngram_range=(1, 2),
    min_df=2,
    strip_accents="unicode",
    lowercase=True,
)


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(**VECTORIZER_PARAMS)),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", C=4.0, random_state=SEED
        )),
    ])


def _url_block(texts):
    from .urlfeat import matrix
    return np.asarray(matrix(list(texts)), dtype=float)


def _url_block_any_tld(texts):
    """The same 12 features, computed with urlfeat's own wider url pattern.

    Module-level rather than a closure so the pipeline stays picklable.
    """
    from .urlfeat import matrix
    return np.asarray(matrix(list(texts), any_tld=True), dtype=float)


def build_with_url_features(*, any_tld: bool = False) -> Pipeline:
    """The same text model plus structural URL features.

    `any_tld=False` is arm D, deployed on the phone from 2026-12-14 until arm
    F replaced it the same day. Its Swift port is asserted at parity over
    42,474 fixture rows and it remains the rollback.

    `any_tld=True` is arm F. It computes the identical 12 features over
    `urlfeat.URL_RE_ANY_TLD`, which parses a scheme-less host whatever its
    TLD. The reason it exists: arm D's features can be switched off for the
    price of a domain registration, because `data.URL_RE` only matches a
    bare host on a TLD in `_BARE_TLDS`, and 1,720 of 2,459 NC State training
    campaigns with a parsed host lose it to a `.com` -> `.co` swap. Arm F is
    not a free win - it newly parses a host in 10.18% of all real messages,
    including `bit.ly` links in benign text, so `n_urls` sees a different
    world and every learned weight shifts. Measured in reports/retrain.md.
    """
    return Pipeline([
        ("feats", FeatureUnion([
            ("tfidf", TfidfVectorizer(**VECTORIZER_PARAMS)),
            ("url", FunctionTransformer(
                _url_block_any_tld if any_tld else _url_block, validate=False)),
        ])),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", C=4.0, random_state=SEED
        )),
    ])


class StructuralOverride(BaseEstimator, ClassifierMixin):
    """Let verified structure overrule the text model instead of voting.

    In a feature union, one binary feature loses to ~23,000 TF-IDF
    dimensions: `reports/retrain.md` shows the model flagging messages whose
    link is demonstrably registered to the brand they name. This forces the
    verdict to ham when `brand_verified_strict` holds.

    The override is deliberately one-directional. It can only CLEAR a
    message, never condemn one, so a bug here costs recall and never
    manufactures a false accusation. `brand_verified_strict` demands that
    every URL in the message resolve to a domain of a brand the message
    names, with nothing structurally suspicious anywhere - which is why the
    plain `brand_verified` is not used: one decoy legitimate link would
    otherwise switch the filter off.
    """

    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        self.base_ = (self.base or build_with_url_features()).fit(X, y)
        return self

    def predict_proba(self, X):
        from .urlfeat import features
        proba = self.base_.predict_proba(X)
        for i, text in enumerate(list(X)):
            if features(text)["brand_verified_strict"]:
                proba[i] = (1.0, 0.0)
        return proba
