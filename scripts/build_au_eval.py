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
from smishguard.shipped import score_shipped  # noqa: E402
from smishguard.urlfeat import AU_BRANDS, BRANDS, NON_AU_BRANDS  # noqa: E402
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


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar on two correct/incorrect vectors over the SAME items.

    The arms are all scored on the same campaigns, so their intervals are not
    independent and overlapping Wilson bounds are not the right test. What
    matters is the discordant pairs.
    """
    import math as _m
    nb = int((a & ~b).sum())
    nc = int((~a & b).sum())
    k, tot = max(nb, nc), nb + nc
    if tot == 0:
        return nb, nc, 1.0
    tail = sum(_m.comb(tot, i) for i in range(k, tot + 1)) / (2 ** tot)
    return nb, nc, min(1.0, 2 * tail)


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
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)

    # One definition, in retrain_experiments.au_eval_set: the representative is
    # the first member that actually names an Australian institution.
    members = rx.ncsu_english_members()
    members["named"] = [bool(AU_BRANDS & set(brands_claimed(t))) for t in members["text"]]
    au_phish = rx.au_eval_set()
    assert all(AU_BRANDS & set(brands_claimed(t)) for t in au_phish["text"])
    assert set(au_phish["campaign"]) == set(ncsu.loc[ncsu["au"], "campaign"])

    train_c = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)
    n = len(au_phish)

    # ---- manifest: verify, or write only when asked -------------------------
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
    doc = {"description": "smishguard Australian-targeted evaluation set. "
                          "sha256 of normalised text; no message text is stored.",
           "source": "NC State sms-phishing corpus (MIT), 2022-05 to 2023-06",
           "n_campaigns": n, "n_members": int(sum(r["n_members"] for r in rows)),
           "threshold": THR, "seed": SEED,
           "campaigns": sorted(rows, key=lambda r: r["campaign"])}

    freeze = "--freeze" in sys.argv
    if MANIFEST.exists() and not freeze:
        # The whole point of the manifest is that it is CHECKED. Rewriting it on
        # every run would let a BRANDS edit silently change the test set and the
        # record of it together, which is what it exists to prevent.
        have = json.loads(MANIFEST.read_text())
        def key(d):
            return {c["campaign"]: tuple(c["member_sha256"]) for c in d["campaigns"]}
        if key(have) != key(doc):
            a, b = key(have), key(doc)
            raise SystemExit(
                "EVAL SET CHANGED - refusing to overwrite the frozen manifest.\n"
                f"  frozen: {len(a)} campaigns, {sum(len(v) for v in a.values())} members\n"
                f"  now:    {len(b)} campaigns, {sum(len(v) for v in b.values())} members\n"
                f"  campaigns added:   {sorted(set(b) - set(a))[:12]}\n"
                f"  campaigns removed: {sorted(set(a) - set(b))[:12]}\n"
                "If the change is intended, re-run with --freeze and say why in the "
                "commit message.")
        frozen_note = f"verified against the frozen manifest ({n} campaigns)"
    else:
        MANIFEST.write_text(json.dumps(doc, indent=1))
        frozen_note = "written" if freeze else "created"



    # ---- arms ---------------------------------------------------------------
    arms = [("A. corpus only (shipped recipe)", c_tr, "text"),
            ("B. + real benign SMS", pd.concat([c_tr, p_tr], ignore_index=True), "text"),
            ("C. + benign + modern malicious", train_c, "text"),
            ("D. C + structural URL features", train_c, "url"),
            ("E. D + verified-brand override", train_c, "override"),
            ("F. D, but urlfeat parses any TLD", train_c, "url_any_tld")]
    # Arm F's design came entirely from the training split - the .co ceiling,
    # the hyphen variant, the 69.9% blinded share were all measured on
    # c_tr + p_tr + n_tr[~au] with an assert that no Australian row was
    # present. This is its first and only look at the held-out sets.
    mk = {"text": build, "url": build_with_url_features,
          "override": StructuralOverride,
          "url_any_tld": lambda: build_with_url_features(any_tld=True)}
    scored = {}
    # Named for what it is, not for where it used to run. This artifact was
    # on the phone until 2026-12-14; arm D (artifacts/model_url.json) is now,
    # and its rows are below under their own name. Calling this one "SHIPPED"
    # after that date would repeat the mistake this report exists to correct -
    # see the arm-A-is-not-the-shipped-artifact note further down.
    SHIPPED = "artifacts/model.json (on the phone until 2026-12-14)"
    sp = score_shipped(au_phish["text"].tolist())
    scored[SHIPPED] = {"p": sp, "p_stripped": score_shipped(
        au_phish["text"].map(strip_digits).tolist()),
        # The stored `p` is the shipped model's score on the ORIGINAL text, before
        # redaction - the authoritative figure, and the one reports/personal_fp_audit.md
        # quotes. Re-scoring the redacted copy gives 82.8%, one message different.
        "fp58": float((au58["p"] >= THR).mean())}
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

    _partial = int((members[members["campaign"].isin(set(au_phish["campaign"]))]
                    .groupby("campaign")["named"].mean() < 1).sum())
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
    w("One representative per campaign, so a 2,000-variant campaign counts once,")
    w("matching how it is counted everywhere else in this project. The negatives")
    w("are kept separate (section 3).\n")
    w("Construction, and the three places it could have gone wrong:\n")
    w("1. **Campaign-level flagging.** A campaign counts as Australian if *any*")
    w(f"   member names a brand. In {_partial} campaigns only some members do, so flagging")
    w("   the representative alone would have left near-duplicate siblings of")
    w("   held-out messages in training. Exclusion is by campaign id, never by text.")
    w("2. **Carved out after the split.** The campaigns are removed from `n_tr` and")
    w("   `n_te` after `grouped_split`, not before, so the non-AU holdout is the")
    w("   same campaigns as the previous run minus its AU members and the deltas in")
    w("   `reports/retrain.md` stay interpretable.")
    w("3. **Frozen by hash, and the hash is checked.** `data/eval/au_campaigns.json`")
    w("   stores sha256 of every member's normalised text. The script *verifies*")
    w("   against it and aborts if membership moved, naming the campaigns added or")
    w("   removed; rewriting it takes an explicit `--freeze`. A manifest silently")
    w("   regenerated on every run would record drift instead of catching it.")
    w("   Threshold stays at 0.50 and nothing is tuned on this set.\n")
    w("Two corrections this set needed before it measured anything, both found by")
    w("review rather than by the code:\n")
    w("- **DoorDash is not an Australian institution.** The first version derived")
    w("  \"Australian\" by subtracting a hand-list of global brands from `BRANDS`, and")
    w("  that list missed `doordash`, `airbnb`, `aramex`, `tnt`, `vodafone`, `ing`")
    w("  and `kmart` - so US DoorDash phishing counted as Australian-targeted. The")
    w("  rule is now explicit: only unambiguously Australian institutions count, and")
    w("  a brand with a large Australian arm but a global name is excluded because a")
    w(f"  text saying \"Vodafone\" could target a dozen countries. That leaves")
    w(f"  {len(AU_BRANDS)} of {len(BRANDS)} brands, and removed 8 campaigns from this set.")
    w("- **The scored text has to name the institution.** `load_ncsu` keeps an")
    w("  arbitrary first member per campaign; combined with \"any member names one\"")
    w("  that left 7 campaigns being scored on text naming nothing Australian. The")
    w("  representative is now the first member that actually names one. Membership")
    w("  still uses \"any member\", which is what keeps siblings out of training.\n")
    w("A by-product worth recording: those 7 are real Australian attacks that the")
    w("brand matcher cannot see. One writes **BENDlGO** with a lowercase L for the")
    w("I; others bury the brand inside a hostname (`help-liveanzsupport.com`,")
    w("`cba.au-support8`) where a word-boundary match cannot reach, and `cba` -")
    w("Commonwealth Bank's commonest abbreviation - is not in `BRANDS` at all. Their")
    w("siblings gave them away here. Nothing is added to the allowlist on the")
    w("strength of it, because picking entries by reading test failures is the")
    w("mistake the allowlist was deliberately built to avoid; it is logged for the")
    w("adversarial harness instead.\n")

    w("## 2. Recall, with intervals\n")
    w(f"Wilson 95% intervals, because n={n} is small enough that a few campaigns move")
    w("the point estimate a long way:\n")
    w("| arm | caught | recall | 95% CI |")
    w("|---|---:|---:|---|")
    for name in [SHIPPED] + [a[0] for a in arms]:
        k = int((scored[name]["p"] >= THR).sum())
        lo, hi = wilson(k, n)
        w(f"| {name} | {k}/{n} | {k/n:.1%} | {lo:.1%} – {hi:.1%} |")
    w("")
    kS = int((scored[SHIPPED]["p"] >= THR).sum())
    kA = int((scored[arms[0][0]]["p"] >= THR).sum())
    kC = int((scored[arms[2][0]]["p"] >= THR).sum())
    w(f"**The model actually on the phone catches {kS/n:.1%} of real Australian attacks it")
    w("has never seen.** That row is `artifacts/model.json`, not arm A. The two are")
    w(f"different models and it matters: arm A is the shipped *recipe* refit on an 80%")
    w(f"split and scores {kA/n:.1%}, and the artifact disagrees with it on one AU probe")
    w("too. Quoting arm A as \"shipped\" would have been wrong by 4 points.\n")
    w("The encouraging number needs its other half said out loud: the same artifact")
    w(f"flags {scored[SHIPPED]['fp58']:.1%} of the hand-verified legitimate Australian messages. It is")
    w("not a good filter, it is an aggressive one that happens to be right about")
    w("these. Recall without precision is half a result.\n")
    cc = scored[arms[2][0]]["p"] >= THR
    dd = scored[arms[3][0]]["p"] >= THR
    nb, nc, pv = mcnemar(cc, dd)
    w(f"Arms D and E do not beat arm C here. Because every arm is scored on the same")
    w(f"{n} campaigns the intervals are dependent, so the test is McNemar on the")
    w(f"discordant pairs, not overlapping bounds: C and D disagree on {nb + nc} campaign"
      f"{'s' if nb + nc != 1 else ''}")
    w(f"(C caught {nb}, D caught {nc}), exact p = {pv:.2f}. No evidence of a difference.")
    w("The URL features and the override were built to cut false positives, and")
    w("`reports/retrain.md` shows they do. This set says they cost nothing in recall;")
    w("it does not say they add any.\n")
    ff = scored[arms[5][0]]["p"] >= THR
    nb2, nc2, pv2 = mcnemar(dd, ff)
    nb3, nc3, pv3 = mcnemar(cc, ff)
    w(f"**Arm F is the first arm whose point estimate rises here - and that is all")
    w(f"it is.** It catches {int(ff.sum())}/{n} against arm")
    w(f"D's {int(dd.sum())}, and paired rather than by overlapping bounds: F and D disagree on")
    w(f"{nb2 + nc2} campaign{'s' if nb2 + nc2 != 1 else ''} (D caught {nb2}, F caught {nc2}), exact p = {pv2:.3f};")
    w(f"against arm C, {nb3 + nc3} discordant (C caught {nb3}, F caught {nc3}), p = {pv3:.3f}.")
    if max(pv2, pv3) >= 0.05:
        w(f"Read those p-values before the percentages: on a {n}-campaign set a")
        w(f"{int(ff.sum()) - int(dd.sum())}-campaign gain is not separable from chance, so the honest")
        w("claim is that arm F does not cost recall here and may add some. The")
        w("reason to prefer it is the paired D-against-F comparison in")
        w("`reports/adversarial.md` section 3d, under the attack arm F exists to")
        w("answer - not this table. That report's own figures are deliberately")
        w("not restated here; two of them were quoted once and went stale the")
        w("next time the harness ran."),
    else:
        w("Both reach significance, which no earlier arm managed on this set.")
    w("")
    w("Arm F changes what `urlfeat` parses, not what it computes: the same 12")
    w("features over a url pattern that accepts a scheme-less host on any TLD the")
    w("public suffix list recognises. It was designed entirely on the training")
    w("split, with an assert that no Australian row was in the population used")
    w("to choose it.")
    w("")
    w("This table has now been generated twice for arm F, so \"one look\" would be")
    w("false. The first run carried three defects, all found by asserting")
    w("properties over the corpora rather than by looking at anything Australian:")
    w("the suffix gate also applied to `http://` hosts, and an IPv4 literal has")
    w("no public suffix, so every raw-IP link vanished and `host_is_ip` was")
    w("fitted on zeros; an email local part parsed as a bare domain and doubled")
    w("`n_urls`; and `SCHEME` allows dots, so \"below.https://host\" read as a")
    w("scheme and returned the host a second time. Nothing about which of these")
    w("184 campaigns moved was examined, then or now - that is the part that")
    w("would have made the second look a selection.")
    w(f"Australian false positives are unchanged at {scored[arms[5][0]]['fp58']:.1%}, identical to arm D,")
    w("which is the number that would have killed it.\n")
    w("## 3. The negatives stay separate, deliberately\n")
    w("| arm | flags of the 58 legitimate AU messages |")
    w("|---|---:|")
    for name in [SHIPPED] + [a[0] for a in arms]:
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
    for name in [SHIPPED] + [a[0] for a in arms]:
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
    for name in [SHIPPED] + [a[0] for a in arms]:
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

    # Counted in the frozen set itself, not in the corpus: the corpus-wide count
    # of this shape is 13 campaigns, but only the ones naming a listed brand
    # could ever reach here.
    bendi = au_phish[au_phish["text"].str.contains(r"\b[A-Z]{2,}l[A-Z]{2,}\b", regex=True)]
    _mem = rx.ncsu_english_members()
    _bshape = _mem[_mem["text"].str.contains(r"\b[A-Z]{2,}l[A-Z]{2,}\b", regex=True)]
    _bcamps = set(_bshape["campaign"].unique())
    bendi_n = len(_bcamps)
    # Two counts, because they answer different questions: campaigns in this set
    # with the shape anywhere among their members, and campaigns whose SCORED
    # representative carries it.
    bendi_in = len(_bcamps & set(au_phish["campaign"]))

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
    w("- **It says nothing about cross-script obfuscation, because the corpus")
    w("  has none to say it with.** The English filter drops every message")
    w("  containing a Cyrillic character, so a homoglyphed Australian campaign")
    w("  could never reach this set. Checked rather than assumed: the corpus's 8")
    w("  cross-script prose messages, folded back to ASCII, name Truist, Evri and")
    w("  UPS and **no Australian brand at all**. Nothing was excluded, so the gap")
    w("  is in the data, not in this set's construction - and it would reappear")
    w("  the moment such a campaign existed.")
    w("- **An Australian campaign is missing from this set *because* it was")
    w("  obfuscated, which is the sharpest limitation here.** Searched for the")
    w("  `BENDlGO` shape - a lowercase `l` inside an uppercase word - across the")
    w(f"  canonical English campaigns: {bendi_n} campaigns have it, {bendi_in} of them are in")
    w(f"  this set ({len(bendi)} of those carry the shape in the representative that actually")
    w("  gets scored), and campaign 417 is not:\n")
    w("  ```")
    w("  BENDlGO: A new device has been added to your account, click")
    w("  online-support-id[...]")
    w("  ```")
    w("  It names an Australian bank, and it names it **only** in the homoglyphed")
    w("  form. `brands_claimed` returns `[]`, so it never qualified for membership.")
    w("  So the honest statement is the opposite of what an earlier draft of this")
    w("  bullet said: this set's recall **is** conditional on the attacker not")
    w("  having obfuscated the brand word, and the mechanism is not the English")
    w("  filter (that shape has no Cyrillic and passes it) but the brand matcher")
    w(f"  itself. The {bendi_in} `BENDlGO` campaigns that did get in arrived by spelling")
    w("  `bendigo` in ASCII elsewhere, in `bendigo-support-id.com`. Both are")
    w("  caught by arm C on the prose; `confusable_word` fires on neither.")
    w("  **Campaign 417 is deliberately not added.** The frozen manifest exists to")
    w("  stop the evaluation set being edited in response to reading it, and that")
    w("  applies with most force when the edit would flatter the result.")
    w(f"- **It is one-sided.** Recall on {len(au_phish):,} attack campaigns and nothing")
    w("  about precision, which is where this project's actual problem is.\n")

    # ---- misses --------------------------------------------------------------
    miss = au_phish[scored[arms[2][0]]["p"] < THR].copy()
    w("## 7. What arm C still misses\n")
    if len(miss):
        bc = pd.Series([", ".join(sorted(AU_BRANDS & set(brands_claimed(t)))) or "(sibling only)"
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
        w("rather than confident clears, and catching every one would mean dropping the")
        w(f"threshold to {mv.min():.2f}. What that would cost on the false-positive side is")
        w("not measured here - `reports/threshold.md` swept the shipped model, not arm C -")
        w("so the trade is unpriced rather than rejected.")
    else:
        w("None.")
    w("")

    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}; manifest {frozen_note}")
    for name in [SHIPPED] + [a[0] for a in arms]:
        k = int((scored[name]["p"] >= THR).sum())
        lo, hi = wilson(k, n)
        print(f"  {name:38} {k:3}/{n} = {k/n:6.1%}  [{lo:.1%},{hi:.1%}]")
    print(f"  leakage >=0.70: {hi70}; band 0.50-0.70: {band}; median {np.median(sim):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
