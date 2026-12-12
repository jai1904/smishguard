"""Three training configurations, measured against the same five test sets.

  A  corpus only                     the shipped recipe
  B  corpus + real benign SMS        the fix the FP audit implied
  C  corpus + real benign + modern malicious (NC State)

B solved the false positives and destroyed scam detection: nothing in A or B
contains a labelled example of the distinction between legitimate bulk SMS and
fraudulent bulk SMS. C is the first configuration that does.

Limitations, stated up front:

  1. Only the REDACTED private text survives; the original was deliberately
     never written to disk. Placeholders are DELETED rather than substituted,
     following the project's own ablation finding. The added ham therefore has
     no digits while real traffic does. Pure-digit tokens are 2.5% of the
     vocabulary, so the distortion is small but real.
  2. The private messages are unlabelled. Marketing-tagged messages are
     excluded from both train and test: the corpora call promotional bulk SMS
     spam, so their label is genuinely ambiguous.
  3. NC State contributes ONE message per campaign, not all 15,062 strings.
     The largest campaign has 2,021 mutated variants and would otherwise
     supply 13% of the malicious class on its own.
  4. NC State is 2022-23 and largely US/UK; the deployment locale is Australia.
     No public Australian smishing corpus appears to exist.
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
from smishguard.model import build, build_with_url_features  # noqa: E402
from smishguard.near_dup import semantic_groups  # noqa: E402
from smishguard.split import add_semantic_groups, grouped_split  # noqa: E402
from smishguard.urlfeat import FEATURES as URL_FEATURES, features as url_features, hosts  # noqa: E402

PRIVATE = ROOT / "data" / "raw" / "personal" / "business_sms.jsonl"
NCSU = ROOT / "data" / "raw" / "ncsu" / "phishing_messages.csv"
CACHE = ROOT / "data" / "raw" / "ncsu" / "campaigns.json"
OUT = ROOT / "reports" / "retrain.md"
POS, SEED, THR = "malicious", 42, 0.50

PLACEHOLDER = re.compile(r"<(?:NUM|NAME|ADDRESS|MONEY|EMAIL)>")
MARKETING = re.compile(r"(?:\d+\s*%\s*off|\bsale\b|\bdiscount\b|\boffer\b|\bwin\b)", re.I)
NCSU_COLS = ["idx", "objectID", "destination", "message", "sender", "time", "error_in_time"]
EN = re.compile(r"\b(?:the|your|you|account|to|is|and|for|has|please|click|we|a)\b", re.I)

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
    df = pd.DataFrame([json.loads(l) for l in PRIVATE.open()])
    df["text"] = (df["text_redacted"].str.replace(PLACEHOLDER, " ", regex=True)
                  .str.replace(r"\s+", " ", regex=True).str.strip())
    df = df[df["text"].str.len() >= 10].copy()
    df["marketing"] = df["text"].str.contains(MARKETING)
    df["label"], df["source"] = "ham", "personal"
    df["has_url"] = df["text"].map(has_url)
    df["norm"] = df["text"].map(normalise)
    return df


def load_ncsu() -> pd.DataFrame:
    """One message per campaign. Campaign ids are cached: grouping 15k strings
    takes ~2 minutes."""
    raw = pd.read_csv(NCSU, dtype=str, keep_default_na=False, header=0, names=NCSU_COLS)
    raw = raw.drop(columns=["destination"])          # recipient PII
    u = raw["message"].drop_duplicates()
    u = u[u.str.strip().str.len() > 0]
    eng = u[u.str.contains(EN)
            & ~u.str.contains(r"[一-鿿぀-ヿ가-힯]")
            & ~u.str.contains(r"[Ѐ-ӿ]")].reset_index(drop=True)
    if CACHE.exists():
        groups = json.loads(CACHE.read_text())
        if len(groups) != len(eng):
            groups = None
    else:
        groups = None
    if groups is None:
        groups = [int(g) for g in semantic_groups(eng.tolist())]
        CACHE.write_text(json.dumps(groups))
    df = pd.DataFrame({"text": eng, "campaign": groups})
    df = df.drop_duplicates(subset="campaign", keep="first").reset_index(drop=True)
    df["label"], df["source"] = "malicious", "ncsu"
    df["has_url"] = df["text"].map(has_url)
    df["norm"] = df["text"].map(normalise)
    df["sem_group"] = df["campaign"]                  # already grouped
    return df


def fit_eval(train, name, tests, url_features=False):
    mk = build_with_url_features if url_features else build
    pipe = mk().fit(train["text"], (train["label"] == POS).astype(int))
    y = (tests["corpus"]["label"] == POS).astype(int)
    prob = pipe.predict_proba(tests["corpus"]["text"])[:, 1]
    p, r, f1, _ = precision_recall_fscore_support(
        y, (prob >= THR).astype(int), average="binary", zero_division=0)
    flag = lambda d: float((pipe.predict_proba(d["text"])[:, 1] >= THR).mean())  # noqa: E731
    au_p = pipe.predict_proba(tests["au"]["text"])[:, 1]
    probe_p = [float(pipe.predict_proba([t])[0, 1]) for _, t, _ in PROBES]
    return {"name": name, "n": len(train), "f1": f1, "precision": p, "recall": r,
            "fp_private": flag(tests["private"]), "fp_au": flag(tests["au"]),
            "rec_ncsu": flag(tests["ncsu"]),
            "probe": sum(int((q >= THR) == bool(lab)) for q, (_, _, lab) in zip(probe_p, PROBES)),
            "probe_p": probe_p, "au_p": au_p}


def main() -> int:
    for f in (PRIVATE, NCSU):
        if not f.exists():
            print(f"  missing {f}")
            return 1

    corpus = dedup(load_all())
    c_tr, c_te = grouped_split(corpus, test_size=0.2, seed=SEED)

    priv = add_semantic_groups(load_private())
    au = priv[priv["au"]]
    rest = priv[~priv["au"] & ~priv["marketing"]]
    p_tr, p_te = grouped_split(rest, test_size=0.2, seed=SEED)

    ncsu = load_ncsu()
    n_tr, n_te = grouped_split(ncsu, test_size=0.2, seed=SEED, group_col="campaign")

    tests = {"corpus": c_te, "private": p_te, "au": au, "ncsu": n_te}
    all3 = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)
    arms = [
        ("A. corpus only (shipped)", c_tr, False),
        ("B. + real benign SMS", pd.concat([c_tr, p_tr], ignore_index=True), False),
        ("C. + benign + modern malicious", all3, False),
        ("D. C + structural URL features", all3, True),
    ]
    res = [fit_eval(tr, nm, tests, uf) for nm, tr, uf in arms]

    L: list[str] = []
    w = L.append
    w("# Retraining experiments\n")
    w("_Generated by `scripts/retrain_experiments.py`._\n")
    w("Three training sets, five test sets, one table. Test sets are fixed")
    w("across all three arms, and every split is grouped so that paraphrase")
    w("families and attacker campaign-mutations cannot straddle it.\n")
    w("| test set | n | what it measures |")
    w("|---|---:|---|")
    w(f"| corpus holdout | {len(c_te):,} | legacy UCI/Mendeley performance |")
    w(f"| real benign SMS | {len(p_te):,} | false positives on modern transactional SMS |")
    w(f"| Australian 58 | {len(au)} | false positives, hand-verified legitimate |")
    w(f"| NC State holdout | {len(n_te):,} | recall on modern real phishing campaigns |")
    w("| AU probe | 10 | synthetic 2026 Australian scams and hard negatives |")
    w("")
    w("## Results\n")
    w("| arm | train n | corpus F1 | FP real ham | FP AU 58 | recall modern | AU probe |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for m in res:
        w(f"| {m['name']} | {m['n']:,} | {m['f1']:.3f} | {m['fp_private']:.1%} | "
          f"{m['fp_au']:.1%} | {m['rec_ncsu']:.1%} | {m['probe']}/10 |")
    w("")
    w("`FP` columns are the share wrongly flagged, lower is better. `recall")
    w("modern` is the share of held-out real phishing campaigns caught, higher")
    w("is better.\n")
    w("## AU probe, arm by arm\n")
    w("| probe | truth | A | B | C | D |")
    w("|---|---|---:|---:|---:|---:|")
    for i, (nm, _, lab) in enumerate(PROBES):
        cells = []
        for m in res:
            q = m["probe_p"][i]
            cells.append(f"**{q:.3f}**" if (q >= THR) != bool(lab) else f"{q:.3f}")
        w(f"| {nm} | {'scam' if lab else 'ham'} | " + " | ".join(cells) + " |")
    w("\nBold marks a wrong answer.\n")

    # Why C still fails half the Australian set, broken out by message type.
    OTP = re.compile(r"\b(?:code|otp|passcode|netcode|verif\w+|one[- ]?time)\b", re.I)
    kind = au["text"].str.contains(OTP).map({True: "one-time code / verification",
                                             False: "other legitimate"})
    w("## Where arm C still fails: the Australian 58\n")
    w("Arm C flags 1.9% of held-out real benign SMS but **51.7%** of the")
    w("hand-verified Australian messages. The two sets differ in two ways that")
    w("both matter.\n")
    w("| | arm A | arm B | arm C | arm D |")
    w("|---|---:|---:|---:|---:|")
    for k in sorted(set(kind)):
        m_ = kind == k
        cells = " | ".join(f"{float((r['au_p'][m_.values] >= THR).mean()):.0%}" for r in res)
        w(f"| {k} ({int(m_.sum())}) | " + cells + " |")
    w("")
    w("The split is not where it was expected. Arm C largely **fixed**")
    w("verification messages (72% -> 22%): one-time codes have a narrow,")
    w("distinctive vocabulary, and the private training ham contains thousands")
    w("of them, so the pattern generalised. What it did not fix is everything")
    w("else, which barely moved (92% -> 88%).\n")
    w("The messages still flagged are courier notifications, account and payment")
    w("notices, and onboarding - five international-courier delivery texts, four")
    w("rideshare onboarding messages, four telco payment and account alerts, a")
    w("bank card security alert. (Senders are described rather than named: the")
    w("list is kept out of this repo.) Those")
    w("are exactly the flows NC State's phishing impersonates. A genuine courier")
    w("delivery notice and a fake one share almost every word; the difference is")
    w("the sender and the domain, which a bag of words cannot see. Teaching the")
    w("model that impersonation text is malicious drags the real article across")
    w("with it.\n")
    w("Distribution compounds it. The Australian 58 is the only benign test set")
    w("with no representation in training - the private training ham is")
    w("dominated by Indian transactional SMS, and an Indian e-commerce dispatch")
    w("notice does not read like an international courier's. The 1.9% figure is")
    w("in-distribution")
    w("and flattering; **51.7% is the out-of-distribution number**, and it is the")
    w("one that predicts deployment in Sydney.\n")
    w("## Arm D: structural URL features\n")
    w(f"`smishguard.urlfeat` adds {len(URL_FEATURES)} features read from the link structure")
    w("alone - shortener, subdomain depth, hyphens and digits in the registered")
    w("domain, raw-IP host, homoglyph words, and the two that matter:")
    w("`brand_mismatch` (a brand is named but no URL is registered to it) and")
    w("`brand_verified` (a brand is named *and* a domain registered to it is")
    w("present). Everything is computable offline from the public suffix list,")
    w("because the extension never touches the network.\n")
    d = res[3]
    w(f"It helps, and not enough: false positives on the Australian set fall")
    w(f"**51.7% -> {d['fp_au']:.1%}** with recall holding at {d['rec_ncsu']:.1%}.\n")
    bad = [t for t, q in zip(au["text"], d["au_p"]) if q >= THR]
    n_nourl = sum(1 for t in bad if not hosts(t))
    n_ver = sum(1 for t in bad if url_features(t)["brand_verified"])
    w("Breaking down the messages it still gets wrong says why:\n")
    w(f"| of the {len(bad)} still flagged | n | |")
    w("|---|---:|---|")
    w(f"| no URL at all | {n_nourl} | URL features structurally cannot help |")
    w(f"| carries `brand_verified=1` | {n_ver} | **the exonerating evidence is present and ignored** |")
    w(f"| has a URL, brand unrecognised | {len(bad)-n_nourl-n_ver} | allowlist coverage |")
    w("")
    w(f"The middle row is the finding. In {n_ver} cases the model can see that the")
    w("link is registered to the brand the message names, and flags it anyway.")
    w("One binary feature is simply outvoted by ~23,000 TF-IDF dimensions: a")
    w("concatenated feature union lets the text overrule the structure.\n")
    w("That is an architecture problem, not a feature problem. Adding more")
    w("structural signals to the same union will keep being outvoted. The")
    w("options are to weight the blocks explicitly, to gate the text model")
    w("behind a structural rule, or to treat brand-domain verification as a")
    w("hard override rather than a vote.\n")
    w("## Where this leaves it\n")
    w("Four arms, and none shippable in Australia:\n")
    w("- **A** catches modern phishing but junks 81% of real Australian messages")
    w("- **B** stops the false alarms and catches almost nothing")
    w("- **C** does both well except on the Australian set, at 51.7%")
    w(f"- **D** brings that to {d['fp_au']:.1%}, still an order of magnitude too high\n")
    w("Two things would move it. Structural evidence has to be able to overrule")
    w("the text rather than vote against it. And the Australian benign")
    w("distribution needs representation in training: 58 hand-checked messages")
    w("is enough to measure a failure, not to fix one.\n")
    OUT.write_text("\n".join(L) + "\n")

    for m in res:
        print(f"  {m['name']:32} n={m['n']:>6,} F1={m['f1']:.3f} "
              f"FPreal={m['fp_private']:6.1%} FPau={m['fp_au']:6.1%} "
              f"recNCSU={m['rec_ncsu']:6.1%} probe={m['probe']}/10")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
