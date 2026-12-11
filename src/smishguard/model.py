"""Single source of truth for the linear baseline.

Both `scripts/run_baseline.py` (evaluation) and `scripts/export_linear_model.py`
(deployment) build the pipeline here, so the shipped model has by construction
the same *configuration* as the one that was measured. It is not the same fitted
object: evaluation fits on the training split, the export refits on all
deduplicated data.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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
