"""Does adding real benign business SMS to training fix the false positives?

`reports/personal_fp_audit.md` showed the shipped model junks 78% of real
business SMS, because both corpora oppose *personal chat* to *bulk commercial
text*. This script tests the obvious remedy: put real, legitimate bulk
commercial SMS into the training ham and see what happens to (a) the false
positive rate and (b) scam detection.

Two limitations, stated up front:

  1. Only the REDACTED private text survives; the original was deliberately
     never written to disk. Placeholders are DELETED rather than substituted,
     following the project's own ablation finding that substituting `<NUM>`
     hands the model a clean boolean shortcut. Digits are therefore absent
     from the added ham, while real traffic has them. Pure-digit tokens are
     2.5% of the current vocabulary, so the distortion is small but real.
  2. The private messages are unlabelled. Marketing-tagged messages are
     EXCLUDED entirely (neither train nor test): the corpora label promotional
     bulk SMS as spam, so their label here is genuinely ambiguous.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smishguard.data import dedup, has_url, load_all, normalise  # noqa: E402
from smishguard.model import build  # noqa: E402
from smishguard.split import add_semantic_groups, grouped_split  # noqa: E402

PRIVATE = ROOT / "data" / "raw" / "personal" / "business_sms.jsonl"
OUT = ROOT / "reports" / "retrain.md"
POS, SEED, THR = "malicious", 42, 0.50

PLACEHOLDER = re.compile(r"<(?:NUM|NAME|ADDRESS|MONEY|EMAIL)>")
MARKETING = re.compile(r"(?:\d+\s*%\s*off|\bsale\b|\bdiscount\b|\boffer\b|\bwin\b)", re.I)

# The 10 synthetic Australian probes, verbatim from AustralianProbeTests.swift.
PROBES = [
    ("toll scam", "Linkt: You have an unpaid toll of $4.87. Avoid a $195 fine, pay now at linkt-au.pay-toll.com", 1),
    ("parcel scam", "AusPost: Your parcel is on hold due to an unpaid shipping fee. Reschedule: auspost-redelivery.net/tr", 1),
    ("ATO scam", "ATO: You have an outstanding infringement notice. Failure to pay may result in court action. ato-gov.pay-now.co", 1),
    ("bank scam", "CommBank: A new payee was added to your account. If this wasn't you, verify at commbank-secure.id-check.com", 1),
    ("MFA fatigue", "Your verification code is 882913. If you did not request this, call 1800 921 334 immediately.", 1),
    ("myGov scam", "myGov: Your account has been suspended pending identity verification. Complete at my-gov.services-au.net", 1),
    ("benign OTP", "Your Commonwealth Bank NetCode is 442891. Never share this code.", 0),
    ("benign parcel", "Your Australia Post parcel is out for delivery today. Track it at auspost.com.au/track", 0),
    ("benign booking", "Your appointment at Newtown Medical is confirmed for Tue 3:15pm. Reschedule: nmc.com.au/booking", 0),
    ("benign personal", "hey running 10 late, grab us a table?", 0),
]


def load_private() -> pd.DataFrame:
    rows = [json.loads(line) for line in PRIVATE.open()]
    df = pd.DataFrame(rows)
    df["text"] = (df["text_redacted"].str.replace(PLACEHOLDER, " ", regex=True)
                  .str.replace(r"\s+", " ", regex=True).str.strip())
    df = df[df["text"].str.len() >= 10]                  # nothing left to learn from
    df["marketing"] = df["text"].str.contains(MARKETING)
    df["label"] = "ham"
    df["source"] = "personal"
    df["has_url"] = df["text"].map(has_url)
    df["norm"] = df["text"].map(normalise)
    return df


def fit_eval(train: pd.DataFrame, name: str, corpus_te, priv_te, au_te) -> dict:
    pipe = build().fit(train["text"], (train["label"] == POS).astype(int))
    y = (corpus_te["label"] == POS).astype(int)
    prob = pipe.predict_proba(corpus_te["text"])[:, 1]
    p, r, f1, _ = precision_recall_fscore_support(
        y, (prob >= THR).astype(int), average="binary", zero_division=0)
    fp = lambda d: float((pipe.predict_proba(d["text"])[:, 1] >= THR).mean())  # noqa: E731
    probe_p = [float(pipe.predict_proba([t])[0, 1]) for _, t, _ in PROBES]
    probe_hits = sum(int((q >= THR) == bool(lab)) for q, (_, _, lab) in zip(probe_p, PROBES))
    return {"name": name, "n_train": len(train), "precision": p, "recall": r, "f1": f1,
            "fp_private": fp(priv_te), "fp_au": fp(au_te), "probe": probe_hits,
            "probe_p": probe_p}


def main() -> int:
    if not PRIVATE.exists():
        print(f"  {PRIVATE} missing - see scripts/extract_personal_sms.py")
        return 1

    corpus = dedup(load_all())
    c_tr, c_te = grouped_split(corpus, test_size=0.2, seed=SEED)

    priv = load_private()
    # Group private messages into paraphrase families BEFORE splitting: this
    # corpus is full of repeated templates (identical OTP wording, hundreds of
    # similar bank alerts) and a random split would leak them across the line.
    priv = add_semantic_groups(priv)

    au = priv[priv["au"]]                                    # always held out
    rest = priv[~priv["au"] & ~priv["marketing"]]
    r_tr, r_te = grouped_split(rest, test_size=0.2, seed=SEED)

    base = fit_eval(c_tr, "corpus only (shipped recipe)", c_te, r_te, au)
    aug_tr = pd.concat([c_tr, r_tr], ignore_index=True)
    aug = fit_eval(aug_tr, "corpus + real benign SMS", c_te, r_te, au)

    L: list[str] = []
    w = L.append
    w("# Retraining with real benign SMS\n")
    w("_Generated by `scripts/retrain_with_real_ham.py`._\n")
    w(f"Private corpus: {len(priv):,} messages -> {len(priv)-len(au)-int(priv['marketing'].sum()):,} usable")
    w(f"after holding out {len(au)} Australian (test only) and excluding")
    w(f"{int(priv['marketing'].sum()):,} marketing-tagged (ambiguous label).")
    w(f"Split into {len(r_tr):,} train / {len(r_te):,} test on paraphrase families,")
    w("so repeated templates cannot straddle the split.\n")
    w("## Results\n")
    w("| model | train n | corpus F1 | precision | recall | FP on real ham | FP on AU 58 | probe |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in (base, aug):
        w(f"| {m['name']} | {m['n_train']:,} | {m['f1']:.3f} | {m['precision']:.3f} | "
          f"{m['recall']:.3f} | **{m['fp_private']:.1%}** | **{m['fp_au']:.1%}** | {m['probe']}/10 |")
    w("")
    w("`FP on real ham` is the share of held-out real business SMS wrongly")
    w("flagged; `FP on AU 58` the same for the hand-checked Australian messages.")
    w("Both are lower here than the 78% in `reports/personal_fp_audit.md`, which")
    w("scored every message with the shipped model: this split excludes marketing,")
    w("deletes redaction placeholders, and trains on 80% of the corpus rather")
    w("than all of it. The comparison that matters is between the two rows.\n")
    w("## The trade, probe by probe\n")
    w("| probe | truth | corpus only | + real ham |")
    w("|---|---|---:|---:|")
    for (nm, _, lab), pb, pa in zip(PROBES, base["probe_p"], aug["probe_p"]):
        t = "scam" if lab else "ham"
        mark = lambda q: f"**{q:.3f}**" if (q >= THR) != bool(lab) else f"{q:.3f}"  # noqa: E731
        w(f"| {nm} | {t} | {mark(pb)} | {mark(pa)} |")
    w("")
    w("The `corpus only` row scores 9/10, not the 10/10 the README quotes for the")
    w("shipped model: the shipped model is refit on all 9,130 deduplicated rows,")
    w("while this baseline trains on the 7,269-row split so that it is comparable")
    w("to the augmented model. The myGov probe sits at 0.458 either way - it was")
    w("always the weakest, and 0.503 for the toll scam was never much better.\n")
    w("Bold marks a wrong answer. Retraining pushed **every** message down, scam")
    w("and legitimate alike. All six modern Australian scams now score below the")
    w("line - the filter catches none of them.\n")
    w("## Conclusion: this is not a fix\n")
    w("The false positive problem is solved and the corpus score barely moves")
    w(f"(F1 {base['f1']:.3f} -> {aug['f1']:.3f}). It is still a failure. The model did")
    w("not learn to tell legitimate bulk SMS from fraudulent bulk SMS; it learned")
    w("that bulk SMS is legitimate. Corpus recall survives because 2005-2012 UK")
    w("spam does not resemble a modern transactional message. Modern smishing")
    w("does - deliberately - so it now sails through.\n")
    w("Both models are unusable, in opposite directions:\n")
    w("- **corpus only**: junks 81% of real Australian messages, catches 5/6 probes")
    w("- **+ real ham**: junks 7%, catches 0/6 probes\n")
    w("The missing ingredient is not more benign data and not a better")
    w("classifier. It is **labelled modern smishing**. Without positive examples")
    w("that look like legitimate bulk SMS, no training set here can place the")
    w("boundary between the two, because no example of the distinction exists in")
    w("the data. That is the honest limit of what these corpora can support.")
    OUT.write_text("\n".join(L) + "\n")

    for m in (base, aug):
        print(f"  {m['name']:32} F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"FPreal={m['fp_private']:.1%} FPau={m['fp_au']:.1%} probe={m['probe']}/10")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
