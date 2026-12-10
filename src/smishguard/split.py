"""Leakage-resistant splitting.

Four distinct leaks threaten this corpus. A random split defends against none:

  1. exact duplicates                    -> data.dedup
  2. template siblings (same text, different phone number)
                                         -> data.template_key
  3. thesaurus paraphrases of the same message
                                         -> near_dup.semantic_groups   <-- the
     big one: 51.8% of test rows had a train neighbour at cosine >= 0.70
     before this was added
  4. source/label confounding            -> source_holdout + per-source metrics
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .near_dup import THRESHOLD, max_neighbour_similarity, semantic_groups


def add_semantic_groups(df: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Attach `sem_group`: connected components of the near-duplicate graph."""
    out = df.copy()
    out["sem_group"] = semantic_groups(out["text"], threshold)
    return out


def grouped_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    group_col: str = "sem_group",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split that keeps a whole paraphrase family on one side."""
    if group_col not in df.columns:
        df = add_semantic_groups(df)
    n_splits = max(2, int(round(1 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_i, te_i = next(sgkf.split(df["text"], df["label"], groups=df[group_col]))
    return df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)


def source_holdout(
    df: pd.DataFrame, holdout: str = "mendeley"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on one corpus, test on the other."""
    tr = df[df["source"] != holdout].reset_index(drop=True)
    te = df[df["source"] == holdout].reset_index(drop=True)
    return tr, te


def drop_near_train(
    train: pd.DataFrame, test: pd.DataFrame, threshold: float = THRESHOLD
) -> pd.DataFrame:
    """Test rows with no train neighbour at/above threshold.

    For a source-held-out split this is the only honest transfer set: without
    it, "train on UCI, test on Mendeley" is really "test on paraphrases of the
    training data".
    """
    sim = max_neighbour_similarity(train["text"], test["text"])
    return test.loc[sim < threshold].reset_index(drop=True)


def leak_report(
    train: pd.DataFrame, test: pd.DataFrame, threshold: float = THRESHOLD
) -> dict[str, int | float]:
    """Numbers that must be ~0 for the split to be trustworthy.

    `shared_*_groups` are trivially 0 by construction, so the load-bearing
    metric is `test_rows_near_train`, which is measured, not guaranteed.
    """
    sim = max_neighbour_similarity(train["text"], test["text"])
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "shared_exact_texts": len(set(train["norm"]) & set(test["norm"])),
        "shared_template_groups": len(set(train["group"]) & set(test["group"])),
        f"test_rows_near_train (cos>={threshold})": int((sim >= threshold).sum()),
        f"  as % of test": round(100 * float((sim >= threshold).mean()), 2),
        "train_malicious_rate": round(float((train["label"] == "malicious").mean()), 4),
        "test_malicious_rate": round(float((test["label"] == "malicious").mean()), 4),
    }
