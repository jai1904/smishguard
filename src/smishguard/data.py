"""Loaders, normalisation and masking for the raw SMS corpora.

Design note: every loader retains `source`. Provenance is not bookkeeping here -
it is the variable most likely to be confounded with the label, so it must
survive into the split and into evaluation.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

SCHEMA = ["text", "label", "source", "has_url"]

# TLDs safe to match WITHOUT a scheme. Ambiguous two-letter TLDs that collide
# with ordinary words after a missing space ("mail id.convey", "Si.como no",
# "person.Me") are deliberately excluded from the bare-domain branch.
_BARE_TLDS = "com|net|org|info|biz|xyz|top|link|ru|cn|uk|au|edu|gov"

URL_RE = re.compile(
    rf"""(?xi)
    (?:
        (?:https?://|www\.)[^\s<>"']+               # explicit scheme or www host
      | \b
        [a-z0-9](?:[a-z0-9-]*[a-z0-9])?             # label
        (?:\.[a-z0-9-]+)*                           # optional sub-labels
        \.(?:{_BARE_TLDS})                          # unambiguous TLD
        (?![a-z0-9-])                               # ...not glued to more word chars
        (?:/[^\s<>"']*)?                            # optional path
    )
    """
)

# Premium-rate numbers, shortcodes, long digit runs. In UCI-era spam these are
# a stronger giveaway than URLs ("call 09061701461", "text FA to 87121").
NUM_RE = re.compile(r"(?<!\w)[+()]?\d[\d\s().-]{3,}\d(?!\w)")


def normalise(s: str) -> str:
    """Canonical form used for dedup and cross-source matching."""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def has_url(s: str) -> bool:
    return bool(URL_RE.search(str(s)))


def mask(s: str, urls: bool = True, nums: bool = True, placeholder: bool = True) -> str:
    """Remove shortcut-carrying surface features.

    placeholder=True  -> substitute <URL>/<NUM>. Use for TEMPLATE KEYS only.
    placeholder=False -> delete outright. Use for ABLATIONS.

    The distinction is not cosmetic. TfidfVectorizer's default token pattern
    strips the angle brackets, so "<NUM>" becomes the ordinary token "num" and
    the model gains a clean boolean "contains a phone number" feature - the
    very shortcut the ablation is meant to remove. Substituting placeholders
    made the ablation score HIGHER than the unablated baseline.
    """
    out = str(s)
    if urls:
        out = URL_RE.sub(" <URL> " if placeholder else " ", out)
    if nums:
        out = NUM_RE.sub(" <NUM> " if placeholder else " ", out)
    return re.sub(r"\s+", " ", out).strip()


def template_key(s: str) -> str:
    """Group key collapsing near-duplicate spam templates.

    Exact dedup keeps 'call 0906...' and 'call 0907...' as distinct rows; they
    are the same message and must not straddle a train/test split.
    """
    return mask(normalise(s))


def load_uci() -> pd.DataFrame:
    """UCI SMS Spam Collection (2012, UK/Singapore). Binary ham/spam."""
    p = RAW / "uci" / "SMSSpamCollection"
    df = pd.read_csv(p, sep="\t", header=None, names=["label", "text"], quoting=3)
    df["source"] = "uci"
    return df[["text", "label", "source"]]


def load_mendeley() -> pd.DataFrame:
    """Mendeley balanced spam/smishing (2025). Ternary ham/spam/smishing.

    Partly LLM-generated and ~46% derived from UCI - see scripts/audit_sources.py.
    """
    p = RAW / "mendeley" / "Dataset_10191.csv"
    df = pd.read_csv(p).rename(columns={"LABEL": "label", "TEXT": "text"})
    df["source"] = "mendeley"
    return df[["text", "label", "source"]]


def load_all(binary: bool = True) -> pd.DataFrame:
    """Concatenate every available source.

    binary=True collapses {spam, smishing} -> 'malicious' so the corpora share a
    label space. NOTE: this makes the task SMS spam detection, not modern
    smishing detection. See README.
    """
    frames = []
    if (RAW / "uci" / "SMSSpamCollection").exists():
        frames.append(load_uci())
    if (RAW / "mendeley" / "Dataset_10191.csv").exists():
        frames.append(load_mendeley())
    if not frames:
        raise FileNotFoundError("No raw data. Run: python -I scripts/download_data.py")

    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str)
    df["norm"] = df["text"].map(normalise)
    df["group"] = df["text"].map(template_key)
    df["has_url"] = df["text"].map(has_url)
    if binary:
        df["label"] = df["label"].map(
            {"ham": "ham", "spam": "malicious", "smishing": "malicious"}
        )
    return df[SCHEMA + ["norm", "group"]]


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact-duplicate normalised texts and any text with conflicting labels.

    `keep="first"` with UCI loaded first means the 3,440 shared messages are
    attributed to `uci`; `source` therefore reads as "first corpus seen in".
    """
    conflicting = df.groupby("norm")["label"].nunique()
    bad = set(conflicting[conflicting > 1].index)
    out = df[~df["norm"].isin(bad)].drop_duplicates(subset="norm", keep="first")
    return out.reset_index(drop=True)
