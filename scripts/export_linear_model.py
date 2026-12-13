"""Export the linear baseline for on-device scoring in Swift.

coremltools cannot convert a TfidfVectorizer ("Transformer 'TfidfVectorizer()'
not supported"), so the deployment path is: ship the learned parameters as
JSON and reimplement scoring in Swift.

Writes (all gitignored - model.json is derived, and the parity fixtures contain
raw corpus text the repo does not redistribute):

  artifacts/model.json           vocabulary, idf, coefficients, params
  artifacts/parity_tokens.json   hand-picked strings -> sklearn's own analyzer
  artifacts/parity_scores.json   every corpus row -> sklearn's probability
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smishguard.data import dedup, load_all  # noqa: E402
from smishguard.model import VECTORIZER_PARAMS, build  # noqa: E402

OUT = ROOT / "artifacts"

# Xcode copies resources into each target rather than referencing them, so the
# bundled model is a separate file from the one the parity tests check. Keeping
# them in sync here removes the drift: re-exporting refreshes what actually
# ships. These are gitignored - artifacts/model.json is the source of truth.
BUNDLE_COPIES = [
    ROOT / "ios" / "SmishGuardApp" / "SmishGuardApp" / "model.json",
    ROOT / "ios" / "SmishGuardApp" / "MessageFilter" / "model.json",
]

# Edge cases chosen to break a naive Swift reimplementation. Each targets a
# specific divergence between Python's and Swift's text handling.
PARITY_STRINGS = [
    "Call 09061701461 now",                 # digits, token length
    "ok lar joking wif u oni",              # 1-char tokens must be dropped
    "&lt;#&gt; is an entity",               # HTML entities left in UCI
    "You won £1000 cash",              # non-ASCII currency
    "café naïve résumé",  # accents -> strip_accents='unicode'
    "CAFÉ NAÏVE",                 # lowercase BEFORE strip_accents
    "It’s a smart quote",              # U+2019 is not a word char
    "don't split apostrophes",              # ASCII apostrophe
    "emoji \U0001F600 \U0001F4B0 test",     # astral plane: Swift Character != scalar
    "half ½ and ⅕ fifth",         # Numeric_Type but not ASCII digit
    "under_score and snake_case",           # '_' is a word char in Python \w
    "á precomposed vs á",        # NFKD normalisation
    "Tabs\tand\nnewlines  collapse",        # whitespace
    "� replacement char",              # U+FFFD appears in the corpus
    "हिन्दी mixed with english",  # Devanagari
    "RS.5000 PSF Noida",                    # Indian-context tokens
    # Homoglyph evasions taken from real NC State campaigns. These are where the
    # Swift port is most likely to diverge: NFKD folds mathematical alphanumerics
    # to ASCII but leaves Cyrillic alone, so Python and Swift must agree on both
    # halves of that. See reports/adversarial.md.
    "your deIivery is deIayed",             # capital I for l (84 real messages)
    "BENDlGO transfer declined",            # lowercase l inside an uppercase run
    "АuѕРоѕt parcel on hold",               # Cyrillic lookalikes: NFKD must NOT fold
    "\U0001D5E3\U0001D75E\U0001D41E\U0001D656\U0001D668\U0001D41E use this link",  # math alphanumerics: NFKD MUST fold
    "\u2C85es\U00010433\u04BBe\u2166u\U0001D5C5",            # Coptic/Deseret/Roman-numeral mix
    "de\u200blivery on ho\u200cld",          # zero-width joiner/non-joiner
]


def main() -> int:
    df = dedup(load_all())
    pipe = build().fit(df["text"], (df["label"] == "malicious").astype(int))
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    OUT.mkdir(exist_ok=True)

    vocab = {t: int(i) for t, i in vec.vocabulary_.items()}
    model = {
        "format_version": 1,
        "positive_label": "malicious",
        # The Swift loader MUST verify every one of these against what it
        # implements, and refuse to score if any differs.
        "vectorizer_params": {
            "lowercase": bool(vec.lowercase),
            "strip_accents": vec.strip_accents,
            "sublinear_tf": bool(vec.sublinear_tf),
            "ngram_min": int(vec.ngram_range[0]),
            "ngram_max": int(vec.ngram_range[1]),
            "token_pattern": vec.token_pattern,
            "norm": vec.norm,
            "smooth_idf": bool(vec.smooth_idf),
            "analyzer": vec.analyzer,
        },
        "n_features": int(len(vocab)),
        "vocabulary": vocab,
        "idf": [float(x) for x in vec.idf_],
        "coef": [float(x) for x in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
    }
    (OUT / "model.json").write_text(json.dumps(model))
    size_mb = (OUT / "model.json").stat().st_size / 1e6
    print(f"model.json         {len(vocab):,} features, {size_mb:.2f} MB")

    # Refuse to silently downgrade a phone that is running arm D. This script
    # exports the TEXT-ONLY arm; `scripts/export_url_model.py` exports arm D
    # with the structural URL features. Both write the same bundle filename,
    # so running this one after deploying arm D would quietly take the URL
    # features off the device and move Australian false positives from 34.5%
    # back to 82.8% - with every test still passing, because the text parity
    # suite does not care which arm is in the bundle.
    deployed_v2 = []
    for dest in BUNDLE_COPIES:
        if not dest.exists():
            continue
        try:
            if json.loads(dest.read_text()).get("format_version") == 2:
                deployed_v2.append(dest.relative_to(ROOT))
        except (json.JSONDecodeError, OSError):
            pass
    if deployed_v2 and "--force" not in sys.argv:
        print("\nNOT syncing to the Xcode bundles: they currently hold a "
              "format_version 2 (arm D) model.")
        for d in deployed_v2:
            print(f"  {d}")
        print("Overwriting would remove the structural URL features from the "
              "device. Re-run scripts/export_url_model.py to refresh arm D, "
              "or pass --force to deploy the text-only arm on purpose.")
        print("artifacts/model.json was still written.")
        return 0

    synced = 0
    for dest in BUNDLE_COPIES:
        if dest.parent.exists():
            shutil.copyfile(OUT / "model.json", dest)
            synced += 1
            print(f"  synced -> {dest.relative_to(ROOT)}")
    if synced == 0:
        print("  (no Xcode targets found yet; nothing to sync)")

    analyzer = vec.build_analyzer()
    tokens = {s: analyzer(s) for s in PARITY_STRINGS}
    (OUT / "parity_tokens.json").write_text(json.dumps(tokens, ensure_ascii=False, indent=1))
    print(f"parity_tokens.json {len(tokens)} strings from sklearn's own analyzer")

    probs = pipe.predict_proba(df["text"])[:, 1]
    (OUT / "parity_scores.json").write_text(json.dumps(
        {"texts": df["text"].tolist(), "probs": [float(p) for p in probs]},
        ensure_ascii=False))
    print(f"parity_scores.json {len(probs):,} corpus rows with sklearn probabilities")

    # Show what the ngram machinery actually produces, so the Swift author can
    # see the expected shape rather than guess it.
    print("\nanalyzer('Call 09061701461 now') ->")
    print(" ", analyzer("Call 09061701461 now"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
