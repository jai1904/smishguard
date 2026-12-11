"""Extract received business-sender SMS from a *copy* of the macOS Messages DB.

Privacy design, because this reads the author's own message history:
  - received SMS only; never iMessage, never sent messages, never a personal
    contact (senders are restricted to alphanumeric IDs and short codes, which
    are businesses by construction);
  - the ORIGINAL text is scored in memory and never written to disk;
  - only a REDACTED copy is persisted, into data/raw/ which is gitignored.

Usage: python -I scripts/extract_personal_sms.py ~/Desktop/chat.db
"""
from __future__ import annotations

import json, math, pathlib, re, sqlite3, sys

import numpy as np

sys.path.insert(0, "src")
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from smishguard.model import VECTORIZER_PARAMS  # noqa: E402

OUT = pathlib.Path("data/raw/personal/business_sms.jsonl")

# Sender IDs belonging to the deployment locale, one per line, read from a
# gitignored file. Kept out of the repo deliberately: the list would otherwise
# disclose the author's bank, telco, insurer and university.
_AU_FILE = pathlib.Path("data/raw/personal/au_senders.txt")
AU_SENDERS = {ln.strip() for ln in _AU_FILE.read_text().splitlines()
              if ln.strip()} if _AU_FILE.exists() else set()

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONGNUM_RE = re.compile(r"\d{4,}")
MONEY_RE = re.compile(r"(?<=[\s])(?:rs\.?|inr|aud|usd|\$)\s?[\d,]+(?:\.\d+)?", re.I)
STREET = (r"Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Place|Pl|Court|Ct"
          r"|Parade|Pde|Crescent|Cres|Highway|Hwy|Terrace|Tce|Way|Close")
ADDRESS_RE = re.compile(rf"\b\d[\d/\-]*\s+(?:[A-Z][a-z]+\s+){{1,3}}(?:{STREET})\b")

# Personal names are read from a gitignored file so they never enter the repo:
# one name or name fragment per line, case-insensitive.
_NAMES_FILE = pathlib.Path("data/raw/personal/names.txt")
_NAMES = [n.strip() for n in _NAMES_FILE.read_text().splitlines()
          if n.strip()] if _NAMES_FILE.exists() else []
# Deliberately NOT word-bounded: bank SMS often run a full name together with
# no spaces, so substring matching is the safe direction here. Over-redaction
# is the acceptable failure mode; under-redaction is not.
# Longest first, so surnames are consumed before given names.
NAME_RE = (re.compile("|".join(re.escape(n) for n in
                               sorted(_NAMES, key=len, reverse=True)), re.I)
           if _NAMES else None)


def redact(s: str) -> str:
    """Strip anything that identifies the author or carries a secret."""
    s = EMAIL_RE.sub("<EMAIL>", s)
    s = ADDRESS_RE.sub("<ADDRESS>", s)
    if NAME_RE is not None:
        s = NAME_RE.sub("<NAME>", s)
    s = MONEY_RE.sub("<MONEY>", s)
    s = LONGNUM_RE.sub("<NUM>", s)          # OTPs, account tails, order ids
    return s


_M = json.loads(pathlib.Path("artifacts/model.json").read_text())
_VOCAB, _IDF = _M["vocabulary"], np.asarray(_M["idf"])
_COEF, _B = np.asarray(_M["coef"]), _M["intercept"]
_ANALYZE = TfidfVectorizer(**VECTORIZER_PARAMS).build_analyzer()


def score(text: str) -> float:
    """Reproduce the shipped model exactly. Verified against all six Swift
    AustralianProbe fixtures to three decimal places."""
    counts: dict[int, int] = {}
    for tok in _ANALYZE(text):
        j = _VOCAB.get(tok)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    if not counts:
        return 1 / (1 + math.exp(-_B))
    idx = np.fromiter(counts, dtype=int, count=len(counts))
    tf = 1.0 + np.log(np.fromiter(counts.values(), dtype=float, count=len(counts)))
    v = tf * _IDF[idx]
    v /= np.linalg.norm(v)
    return 1 / (1 + math.exp(-(float(v @ _COEF[idx]) + _B)))


def main() -> int:
    db = sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path.home() / "Desktop/chat.db")
    con = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
    rows = con.execute("""
        select h.id, m.text,
               datetime(m.date/1000000000 + 978307200,'unixepoch','localtime')
        from message m join handle h on m.handle_id = h.ROWID
        where m.is_from_me = 0 and m.service = 'SMS'
          and (h.id glob '*[A-Za-z]*' or length(replace(h.id,'+','')) <= 6)
          and m.text is not null and length(trim(m.text)) > 0
    """).fetchall()
    con.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for sender, text, when in rows:
            f.write(json.dumps({
                "sender": sender,
                "au": sender in AU_SENDERS,
                "date": when,
                "p": round(score(text), 6),   # scored on the ORIGINAL
                "text_redacted": redact(text),
            }) + "\n")
    print(f"  wrote {len(rows):,} messages -> {OUT}")
    print(f"  Australian-sender subset: {sum(1 for r in rows if r[0] in AU_SENDERS):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
