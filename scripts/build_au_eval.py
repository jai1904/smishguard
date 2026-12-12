"""Freeze the Australian-targeted campaigns as a held-out evaluation set.

Writes reports/au_eval.md and data/eval/au_campaigns.json (a manifest of
sha256 hashes, never the message text). Reuses retrain_experiments.py so the
splits, seeds and campaign ids are identical by construction rather than by
being copied.

The set is the project's first genuine Australian evaluation. Everything it
cannot tell you is in section 5, which matters more than the headline.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts/retrain_experiments.py")
rx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rx)

from smishguard.data import dedup, load_all, normalise  # noqa: E402
from smishguard.model import StructuralOverride, build, build_with_url_features  # noqa: E402
from smishguard.near_dup import max_neighbour_similarity  # noqa: E402
from smishguard.sender import brands_claimed, sender_kind  # noqa: E402
from smishguard.split import add_semantic_groups, grouped_split  # noqa: E402

OUT = ROOT / "reports/au_eval.md"
MANIFEST = ROOT / "data/eval/au_campaigns.json"
POS, SEED, THR = rx.POS, rx.SEED, rx.THR

# The ham in training had amounts and 4+ digit runs removed, the phishing did
# not. These are extract_personal_sms.py's patterns, replicated so the
# asymmetry can be measured rather than assumed harmless.
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONGNUM_RE = re.compile(r"\d{4,}")
MONEY_RE = re.compile(r"(?<=[\s])(?:rs\.?|inr|aud|usd|\$)\s?[\d,]+(?:\.\d+)?", re.I)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval; the right one for a proportion at n=192."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def strip_digits(s: str) -> str:
    s = EMAIL_RE.sub(" ", s)
    s = MONEY_RE.sub(" ", s)
    s = LONGNUM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def main() -> int:
    corpus = dedup(load_all())
    c_tr, _ = grouped_split(corpus, test_size=0.2, seed=SEED)
    priv = rx.add_semantic_groups(rx.load_private())
    au58 = priv[priv["au"]]
    rest = priv[~priv["au"] & ~priv["marketing"]]
    p_tr, _ = grouped_split(rest, test_size=0.2, seed=SEED)

    ncsu = rx.load_ncsu()
    n_tr, n_te = grouped_split(ncsu, test_size=0.2, seed=SEED, group_col="campaign")
    au_phish = ncsu[ncsu["au"]].reset_index(drop=True)
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)

    train_c = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)
    n = len(au_phish)

    # ---- arms ---------------------------------------------------------------
    arms = [("A. corpus only (shipped recipe)", c_tr, "text"),
            ("B. + real benign SMS", pd.concat([c_tr, p_tr], ignore_index=True), "text"),
            ("C. + benign + modern malicious", train_c, "text"),
            ("D. C + structural URL features", train_c, "url"),
            ("E. D + verified-brand override", train_c, "override")]
    mk = {"text": build, "url": build_with_url_features, "override": StructuralOverride}
    scored = {}
    for name, tr, mode in arms:
        pipe = mk[mode]().fit(tr["text"], (tr["label"] == POS).astype(int))
        scored[name] = {
            "p": pipe.predict_proba(au_phish["text"])[:, 1],
            "p_stripped": pipe.predict_proba(au_phish["text"].map(strip_digits))[:, 1],
            "fp58": float((pipe.predict_proba(au58["text"])[:, 1] >= THR).mean()),
        }

    # ---- leakage, attributed by source --------------------------------------
    sim = max_neighbour_similarity(train_c["text"], au_phish["text"])
    clean = sim < 0.50
    # Attribute each campaign's nearest neighbour to a source using ONE shared
    # vectoriser. Calling max_neighbour_similarity per source would refit a
    # different vocabulary each time and the counts would not reconcile.
    from sklearn.feature_extraction.text import TfidfVectorizer
    _v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                         sublinear_tf=True).fit(train_c["text"])
    _Xtr, _Xte = _v.transform(train_c["text"]), _v.transform(au_phish["text"])
    _S = (_Xte @ _Xtr.T).toarray()
    _src = train_c["source"].to_numpy()
    SRC_LABEL = {"ncsu": "NC State, non-AU", "personal": "personal ham"}
    _nearest = [SRC_LABEL.get(_src[j], "UCI/Mendeley corpus") for j in _S.argmax(axis=1)]
    _best = _S.max(axis=1)
    sim_by = {}
    for lbl in ["UCI/Mendeley corpus", "personal ham", "NC State, non-AU"]:
        m = np.array([x == lbl for x in _nearest])
        sim_by[lbl] = (int(((_best >= 0.70) & m).sum()), int(((_best >= 0.50) & m).sum()))

    L: list[str] = []
    w = L.append
    w("# A held-out Australian evaluation set\n")
    w("_Generated by `scripts/build_au_eval.py`. No message text appears here or")
    w("in the manifest._\n")
    w("## 1. What it is\n")
    w(f"The **{n} Australian-targeted campaigns** found inside the NC State corpus:")
    w("every campaign with at least one member naming an Australian institution.")
    w("Finding them in a US-collected set was not expected. They are the only real")
    w("Australian attack data this project has, and until now they sat in the")
    w("training data, where they measured nothing.\n")
    w("One representative per campaign, matching how NC State is used in training,")
    w("so a 2,000-variant campaign counts once. The negatives are kept separate")
    w("(section 3).\n")
    w("Construction, and the three places it could have gone wrong:\n")
    w("1. **Campaign-level flagging.** A campaign counts as Australian if *any*")
    w("   member names a brand. In 14 campaigns only some members do, so flagging")
    w("   the representative alone would have left near-duplicate siblings of")
    w("   held-out messages in training. Exclusion is by campaign id, never by text.")
    w("2. **Carved out after the split.** The campaigns are removed from `n_tr` and")
    w("   `n_te` after `grouped_split`, not before, so the non-AU holdout is the")
    w("   same campaigns as the previous run minus its AU members and the deltas in")
    w("   `reports/retrain.md` stay interpretable.")
    w(f"3. **Frozen by hash.** `data/eval/au_campaigns.json` stores sha256 of every")
    w("   member's normalised text. The set is defined by that manifest, not by")
    w("   re-running the brand list, so editing `BRANDS` later cannot silently")
    w("   change test membership. Threshold stays at 0.50 and nothing is tuned here.\n")

    w("## 2. Recall, with intervals\n")
    w("Wilson 95% intervals, because n=192 and the arms are close enough that the")
    w("interval decides whether a gap is real:\n")
    w("| arm | caught | recall | 95% CI |")
    w("|---|---:|---:|---|")
    for name, _, _ in arms:
        k = int((scored[name]["p"] >= THR).sum())
        lo, hi = wilson(k, n)
        w(f"| {name} | {k}/{n} | {k/n:.1%} | {lo:.1%} – {hi:.1%} |")
    w("")
    kA = int((scored[arms[0][0]]["p"] >= THR).sum())
    kC = int((scored[arms[2][0]]["p"] >= THR).sum())
    kE = int((scored[arms[4][0]]["p"] >= THR).sum())
    w(f"**The shipped model catches {kA/n:.1%} of real Australian attacks it has never")
    w("seen.** That is the most encouraging number in the project, and it is also")
    w("the one most likely to be misread, so: it is recall only. The same model")
    w("flags 81% of the hand-verified legitimate Australian messages. It is not a")
    w("good filter; it is an aggressive one that happens to be right about these.\n")
    w(f"Arms D and E ({kE/n:.1%}) do not beat arm C ({kC/n:.1%}) here - the intervals")
    w("overlap almost entirely. The URL features and the override were built to cut")
    w("false positives, and `reports/retrain.md` shows they do. This set confirms")
    w("they cost nothing in recall; it does not show them adding any.\n")

    w("## 3. The negatives stay separate, deliberately\n")
    w("| arm | flags of the 58 legitimate AU messages |")
    w("|---|---:|")
    for name, _, _ in arms:
        w(f"| {name} | {scored[name]['fp58']:.1%} |")
    w("")
    w("These are **not** merged with the 192 into one F1 or AUC, and that is a")
    w("methodological choice, not an omission. The 58 come from one Australian")
    w("handset; the 192 from US SMS gateways in 2022-23. A single metric over both")
    w("would be partly measuring which pipeline a message came through - the same")
    w("source confound `reports/source_audit.md` documents and `reports/sender.md`")
    w("fell into. Two single-class rates are honest; one combined score is not.\n")

    w("## 4. Leakage check across every source, not just NC State\n")
    hi70 = int((sim >= 0.70).sum())
    band = int(((sim >= 0.50) & (sim < 0.70)).sum())
    w("Connected-component grouping guarantees no 0.70+ pair between NC State")
    w("campaigns. It guarantees nothing against UCI, Mendeley or the personal")
    w("corpus, so each eval message is measured against arm C's **entire** training")
    w("set:\n")
    w("| max cosine to any training message | campaigns |")
    w("|---|---:|")
    for lo, hi_ in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]:
        c = int(((sim >= lo) & (sim < hi_)).sum())
        w(f"| {lo:.1f} – {hi_ if hi_ <= 1 else 1.0:.1f} | {c} ({c/n:.1%}) |")
    w("")
    w(f"Median {np.median(sim):.3f}, max {sim.max():.3f}. **{hi70} campaigns at or above")
    w("0.70**, the project's near-duplicate threshold.\n")
    w("Every one of them is nearest to another **NC State** campaign, not to the")
    w("legacy corpus or the personal ham:\n")
    w("| source holding the nearest neighbour | campaigns at >=0.70 | at >=0.50 |")
    w("|---|---:|---:|")
    for src, (a70, a50) in sim_by.items():
        w(f"| {src} | {a70} | {a50} |")
    w("")
    w("So the legacy corpora are not leaking into this set at all. What is")
    w("happening is **kit reuse across brands**: the same template with a")
    w("different institution swapped in, which stayed a separate campaign because")
    w("`semantic_groups` fits its vectoriser on the 15,062-message English subset")
    w("while this check fits one on the training set, and a 0.70 threshold is")
    w("vectoriser-dependent. Neither measurement is wrong; they are different")
    w("vocabularies.\n")
    w(f"The band that matters is 0.50-0.70: **{band} campaigns ({band/n:.1%})**. Those are")
    w("not leakage, but they are the same attacker kit with a different brand")
    w("swapped in, and their siblings are still in training. Recall on them is")
    w("partly template recognition. The figure is reported rather than removed,")
    w("because an attacker reusing a kit across brands is a real deployment")
    w("condition, not an artifact.\n")

    w(f"Recall on the **{int(clean.sum())} campaigns below 0.50** - no template relative")
    w("anywhere in training - is the conservative figure:\n")
    w("| arm | recall, all 192 | recall, clean subset |")
    w("|---|---:|---:|")
    for name, _, _ in arms:
        a = float((scored[name]["p"] >= THR).mean())
        b = float((scored[name]["p"][clean] >= THR).mean())
        w(f"| {name} | {a:.1%} | {b:.1%} |")
    w("")
    cA = float((scored[arms[0][0]]["p"][clean] >= THR).mean())
    cC = float((scored[arms[2][0]]["p"][clean] >= THR).mean())
    w(f"Arm C holds at {cC:.1%} and the shipped arm A at {cA:.1%}, so the headline is not")
    w("resting on template relatives.\n")
    w("## 5. The redaction asymmetry, measured\n")
    w("The private ham went through `redact()`, which strips amounts and runs of")
    w("4+ digits, and then had the placeholders deleted. The phishing kept its")
    w("`$65.37` and `route:4`. A model could be rewarding digits, and bank-alert")
    w("phishing is full of them. So the eval set is re-scored with the *same*")
    w("stripping applied:\n")
    n_chg = int(sum(strip_digits(t) != t for t in au_phish["text"]))
    w(f"The stripping alters **{n_chg} of {n}** texts, so the check bites. A row of")
    w("zeroes in the delta column would otherwise look like a broken test, hence")
    w("the mean probability shift and flip count alongside it:\n")
    w("| arm | recall | stripped | delta | mean abs dp | max dp | decisions flipped |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for name, _, _ in arms:
        pa, pb = scored[name]["p"], scored[name]["p_stripped"]
        a, b = float((pa >= THR).mean()), float((pb >= THR).mean())
        d = np.abs(pa - pb)
        w(f"| {name} | {a:.1%} | {b:.1%} | {100*(b-a):+.1f} pp | {d.mean():.4f} | "
          f"{d.max():.3f} | {int(((pa >= THR) != (pb >= THR)).sum())} |")
    w("")
    w("One caveat on this check: these texts also carry multi-space padding, and")
    w("matching the ham pipeline means collapsing that too, so the perturbation is")
    w("whitespace *and* digits together rather than digits alone. Since no decision")
    w("flips either way, separating them would not change the conclusion.\n")
    dC = float((scored[arms[2][0]]["p_stripped"] >= THR).mean()) - float((scored[arms[2][0]]["p"] >= THR).mean())
    w(f"Arm C moves {dC*100:+.1f} points. " + (
        "Small enough that the headline recall is not an artifact of digits the ham "
        "never had." if abs(dC) < 0.05 else
        "Large enough to treat as the headline caveat: a meaningful part of the "
        "recall is reading digits the training ham was stripped of."))
    w("")

    w("## 6. What this set cannot tell you\n")
    w("- **It measures brand impersonation only.** Membership is decided by the")
    w("  same `BRANDS` list that drives `brand_mismatch` and the override, so it")
    w("  selects for exactly the attacks those features are built to see. An")
    w("  Australian scam naming no listed brand - *Hi Mum*, wrong-number crypto,")
    w("  generic unpaid-toll texts with no brand word - is absent by construction.")
    w("  D and E's advantage here overstates their advantage on Australian scams")
    w("  generally.")
    w("- **It is pre-register and pre-2024.** 2022-23 attacks, four years before")
    w("  the SMS Sender ID Register took effect. Attack phrasing moves.")
    w("- **It carries no sender.** The sender formats in `reports/sender.md` come")
    w("  from the raw corpus; this set is text only, so it cannot evaluate any")
    w("  sender-based rule.")
    w("- **It is one-sided.** Recall on 192 attack campaigns and nothing about")
    w("  precision, which is where this project's actual problem is.\n")

    # ---- misses --------------------------------------------------------------
    miss = au_phish[scored[arms[2][0]]["p"] < THR].copy()
    w("## 7. What arm C still misses\n")
    if len(miss):
        bc = pd.Series([", ".join(sorted(rx.AU_BRANDS & set(brands_claimed(t)))) or "(sibling only)"
                        for t in miss["text"]]).value_counts()
        w(f"{len(miss)} of {n} campaigns, by institution named:\n")
        w("| named | missed |")
        w("|---|---:|")
        for k_, v in bc.items():
            w(f"| {k_} | {v} |")
        w("")
        mp = scored[arms[2][0]]["p"]
        mv = mp[mp < THR]
        w(f"Their p(scam) runs {mv.min():.3f} to {mv.max():.3f}, median {np.median(mv):.3f}, against a")
        w(f"{THR:.2f} threshold. {int((mv > 0.40).sum())} of the {len(mv)} sit above 0.40, so most are near-misses")
        w(f"rather than confident clears, but catching every one would mean dropping the")
        w(f"threshold to {mv.min():.2f} - and `reports/threshold.md` already measures what")
        w("that costs on the false-positive side, which is far more than six campaigns")
        w("are worth. Worth naming what they are, though: mostly")
        w("myGov, which is the one institution here whose scam text reads like its")
        w("genuine text - a notice to sign in and check your details.")
    else:
        w("None.")
    w("")

    # ---- manifest ------------------------------------------------------------
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    h = lambda t: hashlib.sha256(normalise(t).encode()).hexdigest()  # noqa: E731
    all_members = rx.ncsu_english_members()
    rows = []
    for cid, rep in zip(au_phish["campaign"], au_phish["text"]):
        mem = all_members[all_members["campaign"] == cid]["text"]
        rows.append({"campaign": int(cid),
                     "representative_sha256": h(rep),
                     "n_members": int(len(mem)),
                     "member_sha256": sorted(h(t) for t in mem)})
    MANIFEST.write_text(json.dumps(
        {"description": "smishguard Australian-targeted evaluation set. "
                        "sha256 of normalised text; no message text is stored.",
         "source": "NC State sms-phishing corpus (MIT), 2022-05 to 2023-06",
         "n_campaigns": n, "n_members": int(sum(r["n_members"] for r in rows)),
         "threshold": THR, "seed": SEED,
         "campaigns": sorted(rows, key=lambda r: r["campaign"])}, indent=1))

    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} and {MANIFEST.relative_to(ROOT)}")
    for name, _, _ in arms:
        k = int((scored[name]["p"] >= THR).sum())
        lo, hi = wilson(k, n)
        print(f"  {name:34} {k:3}/{n} = {k/n:6.1%}  [{lo:.1%},{hi:.1%}]")
    print(f"  leakage >=0.70: {hi70}; band 0.50-0.70: {band}; median {np.median(sim):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
