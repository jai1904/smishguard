"""Export arm D - text plus structural URL features - for on-device scoring.

`reports/retrain.md` measures arm D at 34.5% Australian false positives against
the shipped text-only artifact's 82.8%, and arm E (D plus the verified-brand
override) at 22.4%. This writes the arm D parameters so Swift can score them.
The override is a separate decision and is not applied here.

Fitted on the ARMS' TRAINING SPLIT, not on all available data, and that is
deliberate. `scripts/export_linear_model.py` refits on everything, so the
shipped artifact is a different fitted object from the arm that was measured -
which is how this project once came to score arm A and call it "the shipped
model", a bug that took a review to catch and four points of recall to
explain. Fitting the export on the same split the arms use costs some training
data and buys the thing that matters more: every number in `reports/retrain.md`
and `reports/au_eval.md` for arm D applies to THIS artifact, with no second
measurement and no caveat.

Writes (gitignored - derived parameters, and the fixtures carry corpus text the
repo does not redistribute):

  artifacts/model_url.json          text block + the 12 url-feature weights
  artifacts/parity_url_scores.json  texts -> sklearn's probability for arm D

Does NOT touch artifacts/model.json or the Xcode bundle copies. Switching the
phone over is a separate step with its own decision attached: arm E scores the
vishing probe in `reports/adversarial.md` section 4 at 0.0000 where arm D
scores it 0.8341, so deploying the override trades Australian precision for a
bypass that is live rather than hypothetical.

Usage: python -I scripts/export_url_model.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "rx", ROOT / "scripts/retrain_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

from smishguard.data import dedup, load_all  # noqa: E402
from smishguard.model import StructuralOverride, build_with_url_features  # noqa: E402
from smishguard.split import grouped_split  # noqa: E402
from smishguard.urlfeat import FEATURES, features  # noqa: E402

OUT = ROOT / "artifacts"
POS, SEED = rx.POS, rx.SEED

# `--any-tld` exports arm F instead of arm D: the same 12 features over
# `urlfeat.URL_RE_ANY_TLD`, so a scheme-less host is parsed whatever its TLD.
#
# The two arms are indistinguishable from the file alone - same format
# version, same 12 feature names, same 34,148-token vocabulary, because the
# vectoriser is fitted on the same text either way - so the export records
# `url_parser` and `LinearModel` refuses a value it does not implement.
# Without that field a swap would put arm F's weights on arm D's features and
# produce entirely plausible-looking probabilities.
ANY_TLD = "--any-tld" in sys.argv[1:]
ARM = "F" if ANY_TLD else "D"
MODEL_NAME = "model_url_any_tld.json" if ANY_TLD else "model_url.json"
PARITY_NAME = ("parity_url_any_tld_scores.json" if ANY_TLD
               else "parity_url_scores.json")

# Xcode copies resources into each target rather than referencing them, so the
# bundled model is a separate file from the one the parity tests read. Both are
# refreshed here, as `export_linear_model.py` does for the text-only arm, so
# re-exporting updates what actually ships. Gitignored: a model fitted on
# `p_tr` carries private-corpus tokens in its vocabulary, which is the same
# reason `au_senders.txt` is kept out of the repo.
BUNDLE_COPIES = [
    ROOT / "ios" / "SmishGuardApp" / "SmishGuardApp" / "model.json",
    ROOT / "ios" / "SmishGuardApp" / "MessageFilter" / "model.json",
]


def main() -> int:
    # Exactly the arm C/D/E training set from scripts/retrain_experiments.py.
    priv = rx.add_semantic_groups(rx.load_private())
    rest = priv[~priv["au"] & ~priv["marketing"]]
    p_tr, p_te = grouped_split(rest, test_size=0.2, seed=SEED)
    corpus = dedup(load_all())
    c_tr, c_te = grouped_split(corpus, test_size=0.2, seed=SEED)
    ncsu = rx.load_ncsu()
    n_tr, n_te = grouped_split(ncsu, test_size=0.2, seed=SEED, group_col="campaign")
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)
    train = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)

    au_in_train = int(train.get("au", pd.Series(False, index=train.index)).sum())
    if au_in_train:
        print(f"ABORT: {au_in_train} Australian rows in training; both AU sets "
              "are held out and must stay that way")
        return 1
    print(f"training rows {len(train):,} "
          f"(corpus {len(c_tr):,} + private {len(p_tr):,} + ncsu {len(n_tr):,}), "
          f"0 Australian")

    pipe = build_with_url_features(any_tld=ANY_TLD).fit(
        train["text"], (train["label"] == POS).astype(int))
    fu, clf = pipe.named_steps["feats"], pipe.named_steps["clf"]
    vec = fu.transformer_list[0][1]
    vocab = {t: int(i) for t, i in vec.vocabulary_.items()}
    coef = clf.coef_[0]
    n = len(vocab)
    if len(coef) != n + len(FEATURES):
        print(f"ABORT: coef length {len(coef)} != vocab {n} + "
              f"{len(FEATURES)} url features")
        return 1

    OUT.mkdir(exist_ok=True)
    model = {
        # 2 = text block plus a url-feature block. A format_version 1 loader
        # must refuse this file rather than score the text half alone, which
        # would silently drop the features the arm exists for.
        "format_version": 2,
        "positive_label": POS,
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
        "n_features": n,
        "vocabulary": vocab,
        "idf": [float(x) for x in vec.idf_],
        "coef": [float(x) for x in coef[:n]],
        # Order is part of the format: Swift indexes these positionally.
        "url_feature_names": list(FEATURES),
        "url_coef": [float(x) for x in coef[n:]],
        "intercept": float(clf.intercept_[0]),
        # The scoring contract, stated so the Swift side cannot guess it wrong:
        # the text block is L2-normalised by the vectoriser and the url block
        # is raw. FeatureUnion hstacks them without rescaling either.
        "url_block_normalised": False,
        # Which url pattern the 12 features above were computed over. The one
        # thing that distinguishes arm F's export from arm D's.
        "url_parser": "any_tld" if ANY_TLD else "bare_tlds",
    }
    (OUT / MODEL_NAME).write_text(json.dumps(model))
    mb = (OUT / MODEL_NAME).stat().st_size / 1e6
    print(f"{MODEL_NAME}  {n:,} text features + {len(FEATURES)} url, {mb:.2f} MB")
    print("url-feature weights:")
    for name, w in zip(FEATURES, coef[n:]):
        print(f"  {name:<22} {w:+.4f}")

    # Parity population: held-out rows the arm never saw, the whole public
    # corpus, and NC State campaign representatives, which is where the urls
    # are. Text-only corpora cannot exercise the url block at all.
    probe = pd.concat([c_te, p_te, n_te], ignore_index=True)["text"].astype(str)
    reps = ncsu.groupby("campaign")["text"].first().astype(str)

    # Strict verification clears 0 of the 3,329 real campaigns, so no corpus
    # row exercises the override at all and arm E would be parity-tested
    # against arm D's own numbers. These are synthetic, invented here, and
    # NOT drawn from either held-out Australian set - including which text
    # makes a feature fire would be reading off a test set.
    OVERRIDE_PROBES = [
        "AusPost: your parcel is ready. Track at https://auspost.com.au/track",
        "CommBank: card ending 00 approved. Details at https://commbank.com.au",
        "Apple: get the app at https://apps.apple.com/au/app and https://apple.com",
        "myGov: a new message is waiting at https://my.gov.au/notice",
        "Telstra: your bill is ready at https://telstra.com.au/account",
        # ...and the shapes that must NOT clear, beside them
        "CommBank: verify at https://commbank-secure.id-check.com or https://commbank.com.au",
        "CommBank: verify now https://commbank.com.au@evil.ru/login",
        "CommBank: verify https://commbank.com.au,https://evil.ru/login",
        "Your AusPost deIivery is held: https://auspost.com.au/redeliver",
        "Medicare: your claim is processed. See https://bit.ly/3xYzAbC",
        # the vishing shape: every ingredient legitimate, payload off the link
        "CommBank: suspicious transaction. Call 13 22 21 or see https://commbank.com.au",
    ]
    texts = list(dict.fromkeys(
        corpus["text"].astype(str).tolist() + probe.tolist() + reps.tolist()
        + OVERRIDE_PROBES))
    probs = pipe.predict_proba(texts)[:, 1]
    vectors = [[features(t, any_tld=ANY_TLD)[k] for k in FEATURES] for t in texts]

    # Arm E as the real class computes it, not as a reimplementation here, so
    # the Swift override is checked against Python's behaviour rather than
    # against my description of it.
    payload = {
        "url_feature_names": list(FEATURES),
        "url_parser": "any_tld" if ANY_TLD else "bare_tlds",
        "texts": texts,
        "probs": [float(p) for p in probs],
        "url_vectors": vectors,
    }
    if ANY_TLD:
        # No `probs_override`. `StructuralOverride` is arm E, which is arm D
        # plus the override, and it parses with `data.URL_RE`. Pairing its
        # probabilities with an arm F export would make the two sides disagree
        # on exactly the path-decoy rows - where arm D reads `my.gov.au` out
        # of the path and strict verification wrongly holds - and that
        # disagreement would present as a Swift port bug rather than as the
        # arm mismatch it is. The Swift override parity test skips when the
        # field is absent.
        print("  arm E not exported: the override is defined over arm D's parser")
    else:
        armE = StructuralOverride().fit(
            train["text"], (train["label"] == POS).astype(int))
        probs_e = armE.predict_proba(texts)[:, 1]
        payload["probs_override"] = [float(p) for p in probs_e]
        print(f"  arm E (override on): {int((probs_e == 0.0).sum())} of "
              f"{len(texts):,} rows cleared to p=0")
    (OUT / PARITY_NAME).write_text(json.dumps(payload, ensure_ascii=False))
    withurl = sum(1 for v in vectors if v[FEATURES.index("n_urls")])
    print(f"{PARITY_NAME} {len(texts):,} rows ({withurl:,} carrying a url)")

    # Deploy. The extension loads "model.json" from its own bundle. Switching
    # between arm D and arm F IS a file swap, but only because `LinearModel`
    # now reads `url_parser` and parses to match; before that field existed,
    # swapping in arm F would have scored its weights against arm D's
    # features. The override stays off: `StructuralOverride` defaults to
    # `.off` and the extension does not ask for it.
    synced = 0
    for dest in BUNDLE_COPIES:
        if dest.parent.exists():
            shutil.copyfile(OUT / MODEL_NAME, dest)
            synced += 1
            print(f"  deployed arm {ARM} -> {dest.relative_to(ROOT)}")
    if synced == 0:
        print("  (no Xcode targets found; nothing deployed)")
    else:
        print(f"  {synced} bundle copies now carry arm {ARM}. Rebuild in Xcode "
              "to put it on the phone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
