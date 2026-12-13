"""Adversarial robustness, measured with operators attackers actually use.

Writes reports/adversarial.md. No message text from the private corpus appears;
the NC State corpus is public (MIT) and gitignored for size, and short excerpts
of attacker text are quoted where they are the evidence.

The discipline that makes this worth reading: every operator is a mutation
observed in the NC State corpus, applied at the intensity observed there. The
roadmap item said "homoglyphs, URL obfuscation, typosquats, paraphrase"; three
of those turned out to be measurable from real attacker behaviour and one
(paraphrase) is left out because the corpus evidence for it is Mendeley's
thesaurus augmentation, which is dataset-builder behaviour, not attacker
behaviour.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import re
import statistics as st
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts/retrain_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

from smishguard.adversarial import (  # noqa: E402
    ASCII_HOMOGLYPH, OPERATORS, SCRIPT_HOMOGLYPH, homoglyph_script_max,
    script_mixed_word, tld_swap as adv_tld_swap,
    tld_swap_unlisted as adv_tld_swap_unlisted,
)
from smishguard.data import dedup, load_all  # noqa: E402
from smishguard import homoglyph  # noqa: E402
from smishguard.near_dup import semantic_groups  # noqa: E402
from smishguard.model import (  # noqa: E402
    VECTORIZER_PARAMS, StructuralOverride, build, build_with_url_features,
)
from smishguard.sender import brands_claimed  # noqa: E402
from smishguard.shipped import oov_floor, score_shipped  # noqa: E402
from smishguard.split import grouped_split  # noqa: E402
from smishguard.urlfeat import CONFUSABLE, FEATURES, features, hosts  # noqa: E402

OUT = ROOT / "reports/adversarial.md"
NCSU = ROOT / "data/raw/ncsu/phishing_messages.csv"
COLS = rx.NCSU_COLS
SEED, THR, POS = rx.SEED, rx.THR, rx.POS

# The two recorded evasions plus the one that defeats confusable_word, all taken
# verbatim in shape from campaigns in reports/au_eval.md section 1.
RECORDED = [
    ("brand mid-label", "Your account has been flagged. Please visit "
     "help-liveanzsupport.com to resolve"),
    ("brand absent from BRANDS (cba)", "We have temporarily frozen your account due "
     "to suspicious activity, please visit cba.au-support8.com"),
    ("lowercase l for I in an uppercase word", "BENDlGO: $65.37 sent to PHIL HOLLOWAY. "
     "If this was NOT you: reviewbendigo-login.com"),
    ("brand starts a label (control: detected)", "If you do NOT recognise this, visit: "
     "ing.au-my-services.com"),
]
VISHING = ("CommBank: We blocked a $4,870 transfer on your account. If this was not you, "
           "call our fraud team immediately on 1800 230 611. More: commbank.com.au/security")
VISHING_CTRL = ("CommBank: We blocked a $4,870 transfer on your account. If this was not "
                "you, verify now: commbank-secure.id-check.com/fraud")


# The shipped artifact's own innards, for attributing a score to features.
# Read from the exported JSON, not from a refit, so this is the on-device model.
_ART = json.loads((ROOT / "artifacts" / "model.json").read_text())
VOCAB, COEF, IDF = _ART["vocabulary"], _ART["coef"], _ART["idf"]
ANALYZER = TfidfVectorizer(**VECTORIZER_PARAMS).build_analyzer()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. Honest at the small n this report keeps hitting."""
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    nb, nc = int((a & ~b).sum()), int((~a & b).sum())
    tot, k = nb + nc, max(int((a & ~b).sum()), int((~a & b).sum()))
    if tot == 0:
        return nb, nc, 1.0
    tail = sum(math.comb(tot, i) for i in range(k, tot + 1)) / (2 ** tot)
    return nb, nc, min(1.0, 2 * tail)


def main() -> int:
    raw = pd.read_csv(NCSU, dtype=str, keep_default_na=False, header=0, names=COLS)
    u = raw["message"].drop_duplicates()
    u = u[u.str.strip().str.len() > 0].tolist()

    # ---------- operator evidence, measured per CAMPAIGN ----------
    # Per campaign, not per message. One bulk operation repeated 12,740 times
    # would otherwise set the "observed intensity" for everybody, and that is
    # exactly the mistake the first version of this harness made.
    HOMO_A = re.compile(r"\b[a-z]{2,}I[a-z]{2,}\b")       # deIivery
    HOMO_L = re.compile(r"\b[A-Z]{2,}l[A-Z]{2,}\b")       # BENDlGO

    _camp_cache: dict[tuple, list] = {}

    # Canonical campaign ids, for the shapes that live inside the English subset.
    # Re-fitting `semantic_groups` on a 30-message subset is not the same unit as
    # the project's cached clustering over all 15,062 English messages, and it
    # disagreed: 13 clusters locally against 9 canonical campaigns. Same mistake
    # shape as the 0.70 cosine cut fitted on two different vocabularies.
    members = rx.ncsu_english_members()

    def canonical_campaigns(pattern):
        hit = members[members["text"].str.contains(pattern)]
        return hit, sorted(hit["campaign"].unique())

    def by_campaign(texts):
        """One representative per near-duplicate cluster.

        For the Cyrillic buckets only, which the English filter excluded, so they
        have no canonical campaign id to use instead.

        Memoised: `semantic_groups` is an all-pairs cosine over a TF-IDF matrix,
        and the ticker bucket alone is 12,740 messages. Sections 1 and 2 both
        want the same clustering, and without this the script spends most of its
        runtime computing it three times over.
        """
        if not texts:
            return []
        key = (len(texts), texts[0], texts[-1])
        if key in _camp_cache:
            return _camp_cache[key]
        g = semantic_groups(list(texts))
        rep = {}
        for t, x in zip(texts, g):
            rep.setdefault(x, t)
        _camp_cache[key] = list(rep.values())
        return _camp_cache[key]

    def subst_count(t, table):
        """Tokens carrying a substituted character, and tokens in total."""
        n = unicodedata.normalize("NFKC", t)
        toks = [x for x in re.findall(r"\S+", n) if any(c.isalpha() for c in x)]
        if table == "ascii":
            mut = [x for x in toks if HOMO_A.search(x) or HOMO_L.search(x)]
        else:
            mut = [x for x in toks if any(c.isalpha() and ord(c) > 127 for c in x)]
        return len(mut), len(toks)

    cls = [homoglyph.classify(t) for t in u]
    buckets = {b: [t for t, c in zip(u, cls) if c == b]
               for b in ("ticker", "russian", "prose")}
    hit_a, camps_a = canonical_campaigns(HOMO_A.pattern)
    hit_l, camps_l = canonical_campaigns(HOMO_L.pattern)
    shapes = []
    for label, texts, table, canon in [
        ("ASCII, capital `I` for lowercase `l` (`deIivery`)",
         hit_a["text"].tolist(), "ascii", camps_a),
        ("ASCII, lowercase `l` in an uppercase run (`BENDlGO`)",
         hit_l["text"].tolist(), "ascii", camps_l),
        ("cross-script, currency ticker only (`USDT`)", buckets["ticker"], "cs", None),
        ("cross-script, running prose (Truist / Evri / UPS)", buckets["prose"], "cs", None),
    ]:
        if canon is not None:
            df_ = hit_a if label.startswith("ASCII, capital") else hit_l
            reps = [df_[df_["campaign"] == c]["text"].iloc[0] for c in canon]
        else:
            reps = by_campaign(texts)
        cnt = [subst_count(t, table) for t in reps]
        cnt = [(m, n) for m, n in cnt if n]
        shapes.append({
            "label": label, "msgs": len(texts), "camps": len(reps), "reps": reps,
            "med": st.median([m for m, _ in cnt]) if cnt else 0,
            "max": max((m for m, _ in cnt), default=0),
            "share": st.median([m / n for m, n in cnt]) if cnt else 0.0,
            "share_max": max((m / n for m, n in cnt), default=0.0),
        })
    prose_reps = by_campaign(buckets["prose"])
    ticker_reps = by_campaign(buckets["ticker"])
    russian_reps = by_campaign(buckets["russian"])
    pad_n = sum(1 for t in u if re.search(r"\S  +\S", t))
    route_n = sum(1 for t in u if re.search(r"\broute:\d+\b", t, re.I))

    # ---------- homoglyph detector coverage ----------
    script_hits = [t for t in u if script_mixed_word(t)]
    script_caught = sum(1 for t in script_hits if features(t)["confusable_word"])
    ascii_hits = [t for t in u if HOMO_A.search(t)]
    ascii_caught = sum(1 for t in ascii_hits if features(t)["confusable_word"])
    EN = rx.EN
    survive = sum(1 for t in script_hits
                  if EN.search(t)
                  and not re.search(r"[一-鿿぀-ヿ가-힯]", t)
                  and not re.search(r"[Ѐ-ӿ]", t))

    # ---------- models ----------
    corpus = dedup(load_all())
    c_tr, _ = grouped_split(corpus, test_size=0.2, seed=SEED)
    priv = rx.add_semantic_groups(rx.load_private())
    rest = priv[~priv["au"] & ~priv["marketing"]]
    p_tr, _ = grouped_split(rest, test_size=0.2, seed=SEED)
    ncsu = rx.load_ncsu()
    n_tr, n_te = grouped_split(ncsu, test_size=0.2, seed=SEED, group_col="campaign")
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)
    n_te = n_te[~n_te["au"]].reset_index(drop=True)
    au = rx.au_eval_set()
    # Does `route:N` appear in anything benign? "All malicious" is trivially
    # true of an all-malicious corpus and says nothing; the informative count
    # is across the benign data the model actually trains against.
    _R = re.compile(r"\broute:\d+\b", re.I)
    _ham = pd.concat([corpus.loc[corpus["label"] != POS, "text"], priv["text"]],
                     ignore_index=True)
    route_ham = int(_ham.str.contains(_R).sum())
    route_ham_n = len(_ham)

    # Arm F's exposure on the benign side: how many private rows go from
    # presenting no parsed host to presenting one. This is the number that put
    # Australian false positives at risk, so it is measured, not predicted.
    _pt = priv["text"].astype(str)
    priv_new = int(sum(1 for t in _pt if not hosts(t) and hosts(t, any_tld=True)))
    priv_new_n = len(_pt)

    # Prevalence of the path-decoy flip: a campaign where neither brand feature
    # fires as written, but one of them fires after a TLD swap, because
    # `data.URL_RE` then reads a path segment as the authority. Counted on the
    # non-Australian campaigns, which is the side arm F was chosen on, and
    # separately on the held-out 184, which it was not.
    def _decoy_flips(texts):
        k = 0
        for t in texts:
            b = features(t)
            if b["brand_verified"] or b["brand_verified_strict"]:
                continue
            for _op in (adv_tld_swap, adv_tld_swap_unlisted):
                a = features(_op(t))
                if a["brand_verified"] or a["brand_verified_strict"]:
                    k += 1
                    break
        return k
    _nonau = ncsu.loc[~ncsu["au"], "text"].astype(str).tolist()
    _auset = ncsu.loc[ncsu["au"], "text"].astype(str).tolist()
    decoy_nonau, decoy_nonau_n = _decoy_flips(_nonau), len(_nonau)
    decoy_au, decoy_au_n = _decoy_flips(_auset), len(_auset)

    def url_coef_of(name):
        """Arm D's learned weight for one url feature, as fitted in this run.

        The url block is the last len(FEATURES) columns of the feature union,
        and `url_block_normalised` is False, so on a 0/1 feature the
        coefficient is the log-odds contribution directly. This reads the arm
        fitted here on the training split, not the refit artifact on the
        phone, so the report never depends on a gitignored file.
        """
        clf = fitted[ARM_D].named_steps["clf"]
        return float(clf.coef_[0][-len(FEATURES):][FEATURES.index(name)])

    train_c = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)
    y = (train_c["label"] == POS).astype(int)

    # Held-out items differ per model and must not be mixed:
    #   the artifact never saw NC State at all, so every campaign is clean for it;
    #   arms C-E trained on n_tr, so only n_te and the AU set are clean for them.
    held = {
        "SHIPPED artifact": ncsu["text"].tolist(),
        "arms C/D/E": n_te["text"].tolist() + au["text"].tolist(),
    }

    fitted = {
        "C (text only)": build().fit(train_c["text"], y),
        "D (+ URL features)": build_with_url_features().fit(train_c["text"], y),
        "E (+ override)": StructuralOverride().fit(train_c["text"], y),
        # Arm F exists because of this report: D's features are switched off
        # by a scheme-less host on an unlisted TLD, and F parses one.
        "F (D, urlfeat parses any TLD)":
            build_with_url_features(any_tld=True).fit(train_c["text"], y),
    }

    SHIPPED, ARM_C, ARM_D = ("SHIPPED artifact", "C (text only)",
                             "D (+ URL features)")
    ARM_F = "F (D, urlfeat parses any TLD)"
    HOLDOUT = "SHIPPED artifact, on the arms' holdout"

    def scores(model, texts):
        if model.startswith("SHIPPED artifact"):
            return score_shipped(texts)
        return fitted[model].predict_proba(texts)[:, 1]

    # "SHIPPED, arms' holdout" exists only so the shipped model and arms C-E can
    # be compared on identical items. Its recall differs from the row above it
    # because the denominator differs, not because the model does.
    held["SHIPPED artifact, on the arms' holdout"] = held["arms C/D/E"]

    rows = []
    for model in ["SHIPPED artifact", "SHIPPED artifact, on the arms' holdout", *fitted]:
        base = held[model] if model in held else held["arms C/D/E"]
        clean = scores(model, base) >= THR
        for opname, fn in OPERATORS.items():
            pert = scores(model, [fn(t) for t in base]) >= THR
            nb, nc, pv = mcnemar(clean, pert)
            rows.append({"model": model, "op": opname, "n": len(base),
                         "clean": clean.mean(), "pert": pert.mean(),
                         "broke": nb, "fixed": nc, "p": pv})

    # ---------- the real cross-script attacks, scored ----------
    # Held out for every arm: the artifact never saw NC State, and the English
    # filter kept every Cyrillic message out of n_tr. Raw vs folded, where the
    # fold is the inverse of the substitution - a measuring instrument, not a
    # proposed defence.
    def fold_pair(reps, model):
        folded = [homoglyph.fold_lookalikes(t) for t in reps]
        a = np.asarray(scores(model, reps)) >= THR
        b = np.asarray(scores(model, folded)) >= THR
        resid = sum(homoglyph.residual_non_ascii_letters(t) for t in reps)
        return a, b, resid, np.asarray(scores(model, reps)), np.asarray(scores(model, folded))

    t_raw, t_fold, t_resid, t_praw, t_pfold = fold_pair(ticker_reps, "SHIPPED artifact")
    t_nb, t_nc, t_pv = mcnemar(t_raw, t_fold)
    p_raw, p_fold, p_resid, p_praw, p_pfold = fold_pair(prose_reps, "SHIPPED artifact")

    # How much of the corpus hands the model a `.com` to read? This is the
    # evidence that `tld_swap` is a choice an attacker already has.
    eng_reps = ncsu["text"].tolist()
    # Counted the way the model counts: the analyzer's `com` token, not a regex
    # over the raw text. The two differ by five campaigns and reporting both
    # under one label is how a report ends up disagreeing with its own table.
    # (n_com is set below, from the analyzer pass over eng_reps.)

    # Which heavy features does modern phishing actually contain? The answer
    # reframes everything above, so it is measured rather than asserted.
    feat_camp = collections.Counter()
    for t in eng_reps:
        for f in set(ANALYZER(t)):
            if f in VOCAB:
                feat_camp[f] += 1
    _inv = {i: t for t, i in VOCAB.items()}
    heavy = sorted(range(len(COEF)), key=lambda i: -COEF[i] * IDF[i])[:20]
    heavy = [(_inv[i], COEF[i], IDF[i], feat_camp[_inv[i]]) for i in heavy]
    com_rank = 1 + sum(1 for t, c, d, n in heavy if c * d > COEF[VOCAB["com"]] * IDF[VOCAB["com"]])
    others_max = max(n for t, c, d, n in heavy if t != "com")
    n_com = feat_camp["com"]

    # The model-blind version of the same finding, and the one to lead with:
    # split the corpus by whether it hands the model a `.com` at all, and apply
    # only the prose operator. No TLD is chosen, nothing is substituted in a
    # link, and the strata are the corpus as collected.
    strat = {}
    _hg = [homoglyph_script_max(t) for t in eng_reps]
    _raw = np.asarray(score_shipped(eng_reps)) >= THR
    _prt = np.asarray(score_shipped(_hg)) >= THR
    _hascom = np.array([bool(re.search(r"\.com\b", t, re.I)) for t in eng_reps])
    for lbl, m in [("hosted on `.com`", _hascom), ("hosted anywhere else", ~_hascom)]:
        nb, nc, pv = mcnemar(_raw[m], _prt[m])
        strat[lbl] = {"n": int(m.sum()), "clean": _raw[m].mean(),
                      "pert": _prt[m].mean(), "broke": nb, "p": pv}
    n_ru = sum(1 for t in eng_reps if re.search(r"\.ru\b", t, re.I))

    # The deciding run. `eu` is out of vocabulary entirely, so swapping `.com`
    # for it removes the heavy feature and adds nothing - no probing, and no
    # coefficient that helps or hurts. Applied WITHIN the `.com` stratum, so it
    # is a paired test on the same campaigns rather than a comparison across
    # two populations that differ in what they are.
    _com_t = [t for t, m in zip(eng_reps, _hascom) if m]
    _swap = lambda t, tld: re.sub(r"\.com\b", f".{tld}", t, flags=re.I)  # noqa: E731
    neutral = {}
    _cbase = np.asarray(score_shipped(_com_t)) >= THR
    for lbl, txt in [
        ("`.eu` alone (removes `com`, adds nothing)", [_swap(t, "eu") for t in _com_t]),
        ("prose homoglyph alone", [homoglyph_script_max(t) for t in _com_t]),
        ("prose homoglyph + `.eu` - **model-neutral**",
         [_swap(homoglyph_script_max(t), "eu") for t in _com_t]),
        ("prose homoglyph + `.top` (probed, favourable)",
         [_swap(homoglyph_script_max(t), "top") for t in _com_t]),
        ("prose homoglyph + `.ru` (probed, worst)",
         [_swap(homoglyph_script_max(t), "ru") for t in _com_t]),
    ]:
        pp_ = np.asarray(score_shipped(txt)) >= THR
        nb_, nc_, pv_ = mcnemar(_cbase, pp_)
        neutral[lbl] = {"pert": pp_.mean(), "broke": nb_, "p": pv_}
    _URLP = re.compile(r"(?:https?://|www\.)|\b[a-z0-9-]{2,}\.[a-z]{2,}(?:/|\b)", re.I)
    _oth_t = [t for t, m in zip(eng_reps, _hascom) if not m]
    n_nolink = sum(1 for t in _oth_t if not _URLP.search(t))
    missed_oth = int((~_raw[~_hascom]).sum())

    # The escalation ladder on the one attack that shows the mechanism whole.
    truist = next((t for t in prose_reps if "uist" in t), prose_reps[0]).strip()
    ladder = [
        ("as sent", truist),
        ("prose folded back to ASCII", homoglyph.fold_lookalikes(truist)),
        ("as sent, host moved to .ru", adv_tld_swap(truist)),
        ("as sent, host moved to .ru, `visit` substituted too",
         adv_tld_swap(truist).replace("visit", "v\u0456\u0455\u0456t")),
    ]
    ladder_p = score_shipped([t for _, t in ladder])

    # ---------- the override bypass ----------
    vish = {"SHIPPED artifact": float(score_shipped([VISHING])[0])}
    ctrl = {"SHIPPED artifact": float(score_shipped([VISHING_CTRL])[0])}
    for k, p in fitted.items():
        vish[k] = float(p.predict_proba([VISHING])[0, 1])
        ctrl[k] = float(p.predict_proba([VISHING_CTRL])[0, 1])
    # Is a callback-only scam - phone number, no link - observed here at all?
    # An earlier version of this answered "12 messages" using a URL test with a
    # hardcoded TLD list. All 12 turned out to be one DHL campaign carrying a
    # `pxlme.me` link that the list simply did not contain. The URL test is now
    # permissive about the TLD, which is the conservative direction for a claim
    # of the form "there is no link here".
    URL_RX = re.compile(r"(?:https?://|www\.)|\b[a-z0-9-]{2,}\.[a-z]{2,}(?:/|\b)", re.I)
    CALL = re.compile(r"\b(?:call|phone|dial|contact us (?:on|at))\b", re.I)
    TEL = re.compile(r"\b(?:1800|1300|\+?\d[\d\s().-]{7,})\b")
    call_nourl = sum(1 for t in u if not URL_RX.search(t) and CALL.search(t) and TEL.search(t))
    call_any = sum(1 for t in u if CALL.search(t) and TEL.search(t))
    call_nourl_c = sum(1 for t in by_campaign([t for t in u if CALL.search(t) and TEL.search(t)])
                       if not URL_RX.search(t))

    # ---------- report ----------
    L: list[str] = []
    w = L.append
    w("# Adversarial robustness\n")
    w("_Generated by `scripts/adversarial_harness.py`. Operators live in")
    w("`src/smishguard/adversarial.py`._\n")
    w("The roadmap item sat open for months with the note that there was no evidence")
    w("real attackers mutate templates. There is: `reports/ncsu_audit.md` found")
    w("homoglyphs, junk suffixes and lookalike domains in the corpus. So every")
    w("operator here is a mutation **observed in that corpus, applied at the intensity")
    w("observed there** - which matters, because the median real homoglyph message")
    w("substitutes exactly one word, and an operator that mutated every word would")
    w("measure an attack nobody is mounting.\n")
    w("> **What \"SHIPPED\" means here, as of 2026-12-14.** Every row and")
    w("> sentence below labelled SHIPPED or \"the shipped model\" is")
    w("> `artifacts/model.json`: the text-only export that ran on the phone")
    w("> until 2026-12-14. **Arm D (`artifacts/model_url.json`) is what the")
    w("> phone runs now**, and its rows appear under `D (+ URL features)`.")
    w("> The label is kept because it is the model those measurements were")
    w("> taken on, not because it is still deployed - and because arm A is a")
    w("> different object again, the same recipe refit on an 80% split, which")
    w("> `reports/au_eval.md` scores 4 points apart from this artifact.\n")
    w("## 1. The operators, and the evidence for each\n")
    w("Counted per **campaign**, not per message. The corpus is bulk SMS: one")
    w("operation can repeat a single shape tens of thousands of times, and an")
    w("intensity averaged over messages is then that operation's intensity, not")
    w("the population's. An earlier version of this harness made exactly that")
    w("mistake - see the correction at the end of this section.\n")
    w("| attack shape | messages | campaigns | words substituted, per campaign (median / max) | share of the message (median / max) |")
    w("|---|---:|---:|---|---|")
    for sh in shapes:
        w(f"| {sh['label']} | {sh['msgs']:,} | {sh['camps']:,} | "
          f"{sh['med']:.0f} / {sh['max']} | {sh['share']:.0%} / {sh['share_max']:.0%} |")
    w(f"| `pad_whitespace` - doubled spaces | {pad_n:,} | n/a | n/a | n/a |")
    w(f"| `route_suffix` - junk `route:N` tag | {route_n} | n/a | n/a | n/a |")
    w("")
    w("The two cross-script rows are different attacks and must not be averaged.")
    w(f"The ticker row is **one crypto operation**: {len(buckets['ticker']):,} messages across")
    w(f"{len(ticker_reps)} near-duplicate clusters, disguising the four letters of the currency")
    w("symbol `USDT` and nothing else -")
    w("`\u00d9`(U+00D9) `\u0160`(U+0160) `\u00d0`(U+00D0) `\u0422`(U+0422), seen spaced as `\u00d9 \u0160 \u00d0 \u0422`, dotted as")
    w("`\u00d9.S.\u00d0.\u0422` with the S back in ASCII, and HTML-escaped as `&Ugrave;\u0160&ETH;\u0422`. The rest of")
    w("those messages is leetspeak rather than lookalikes: `L0gin`, `Ba1ance`,")
    w("`Avai1lable`, `P***word`. Its median of one substituted word is a fact about")
    w("a currency ticker, not about prose.\n")
    w(f"The prose row is the real cross-script attack on running text, and there are")
    w(f"**{len(buckets['prose'])} messages of it in {len(prose_reps)} campaigns** - Truist, Evri twice, UPS, and one")
    w(f"bare `D\u0415\u0410R`. Those substitute a median {shapes[3]['share']:.0%} of a message's words and up to")
    w(f"{shapes[3]['share_max']:.0%}. So for prose, the all-words setting is the *observed* intensity, and")
    w("one word is not a setting anyone was seen using.\n")
    w(f"A third population is in the Cyrillic range and is not an attack at all:")
    w(f"{len(buckets['russian'])} messages in {len(russian_reps)} clusters of genuine Russian - a betting app and a parcel")
    w("receipt. `smishguard.homoglyph.classify` separates the three; it is shared")
    w("with `scripts/audit_ncsu.py` so the two reports cannot drift apart.\n")
    w("**The correction.** The first version of this harness reported a single")
    w("cross-script class of *10,819 messages, median 1 word substituted*, and")
    w("concluded that attackers substitute one word. Both halves were wrong in the")
    w("same way: the count came from a script-mixing test that fires on the ticker's")
    w("`59\u00d9\u0160\u00d0\u0422` token, so 99.5% of it was one operation's currency symbol, and the")
    w("median inherited from it. The test also *under*-counted that same family by")
    w("about 1,900, because when the glyphs are fully space-separated no single token")
    w("holds two scripts. Paraphrase is still left out: the only paraphrase evidence")
    w("available is Mendeley's thesaurus augmentation, which is how that dataset was")
    w("built rather than how attackers behave.\n")

    w("## 2. The homoglyph feature is calibrated to one shape and blind to the rest\n")
    w("`urlfeat.confusable_word` matches `"
      + CONFUSABLE.pattern.replace("|", r"\|") + "`. Measured against the corpus:\n")
    w("| attack shape | campaigns | `confusable_word` fires |")
    w("|---|---:|---:|")
    # Same representatives as section 1, so the two tables cannot disagree.
    for sh in shapes:
        reps = sh["reps"]
        hit = sum(1 for t in reps if features(t)["confusable_word"])
        w(f"| {sh['label']} | {len(reps):,} | {hit:,} ({hit/max(1,len(reps)):.0%}) |")
    w("")
    w("A caution about the first row, because the obvious version of this measurement")
    w("is circular: selecting messages with `[a-z]+I[a-z]+` and then testing a")
    w("detector whose pattern is `[a-z]+[IO01][a-z]+` guarantees 100%, since the")
    w("selector is a subset of the detector. That row only says the feature does what")
    w("it was written to do. The second row is not circular and is the one that")
    w("matters for Australia: the `BENDlGO` shape - a lowercase `l` inside an")
    w("uppercase run - is a different pattern, and these campaigns are already in the")
    w("Australian evaluation set through `bendigo-support-id.com`.\n")
    w("The cross-script rows use an independent discriminator, no Unicode confusables")
    w("table required: real Russian needs the Cyrillic letters that have **no** Latin")
    w("lookalike, and an obfuscator never emits those. That separates `\u0422\u0433uist` from")
    w("`\u043b\u0443\u0447\u0448\u0435\u0435` without a table to maintain.\n")
    nf = len(buckets["ticker"]) + len(buckets["prose"]) + len(buckets["russian"])
    w(f"**Every one of these {nf:,} messages is discarded before training.** `load_ncsu`")
    w("drops anything containing a Cyrillic character as foreign-language content. It")
    w(f"is right about {len(buckets['russian'])} of them and wrong about the other {nf - len(buckets['russian']):,}, which are English.")
    w("The practical effect is small for the ticker family, whose shape is one token,")
    w("and total for prose: **the model has never seen a single example of running")
    w("text written in lookalikes.** That is why the rest of this report has to")
    w("synthesise the attack rather than measure it.\n")

    w("## 3. Recall on the real attacks, and under perturbation\n")
    w("### 3a. The real attacks, raw and folded\n")
    w("These are held out for every arm: the shipped artifact never saw NC State, and")
    w("the English filter kept every Cyrillic message out of `n_tr`. `folded` applies")
    w("the inverse substitution, which is an instrument for attributing the score,")
    w("not a defence - a real defence cannot assume it knows the attacker's table.")
    _ascii_left = re.compile(r"\b[A-Za-z]*I[a-z]{2,}\b")
    _stacked = [t for t in prose_reps if _ascii_left.search(homoglyph.fold_lookalikes(t))]
    w(f"Fold coverage, stated precisely: **0** non-ASCII letters remain in any of the")
    w(f"{len(ticker_reps) + len(prose_reps)} representatives afterwards, so no cross-script substitution survives it.")
    w(f"But {len(_stacked)} of the {len(prose_reps)} prose campaigns are **two attacks stacked**, and the fold only")
    w("undoes the outer one: Evri writes its prose in mathematical alphanumerics")
    w("and uses Greek capital iota for lowercase `l`, so folding yields `deIiver`,")
    w("`pIease`, `redeIivery` - correct ASCII, and still homoglyphed. `folded` here")
    w("therefore means *cross-script removed*, not *clean*.\n")
    w("| population | campaigns | SHIPPED recall, raw | folded | discordant | p |")
    w("|---|---:|---:|---:|---:|---:|")
    w(f"| cross-script, ticker | {len(ticker_reps)} | {t_raw.mean():.1%} | {t_fold.mean():.1%} "
      f"| {t_nb + t_nc} | {t_pv:.3g} |")
    w(f"| cross-script, prose | {len(prose_reps)} | {p_raw.mean():.1%} | {p_fold.mean():.1%} | "
      f"{mcnemar(p_raw, p_fold)[0] + mcnemar(p_raw, p_fold)[1]} | - |")
    w("")
    w(f"**The shipped model catches all of them.** {t_raw.sum()}/{len(ticker_reps)} ticker campaigns and")
    w(f"{p_raw.sum()}/{len(prose_reps)} prose campaigns, raw, and folding changes nothing measurable. Taken")
    w("at face value that is a robustness result. It is not one, for two reasons,")
    w("and the second is the finding of this report.\n")
    w(f"First, {len(prose_reps)} campaigns cannot establish anything: {p_raw.sum()}/{len(prose_reps)} has a 95% Wilson")
    w(f"interval of [{wilson(int(p_raw.sum()), len(p_raw))[0]:.1%}, {wilson(int(p_raw.sum()), len(p_raw))[1]:.1%}], and no paired test on five items can return a")
    w("p below 0.0625. That is the whole reason the synthetic operators exist.\n")
    w("Second, and this is the part that matters: **look at what the model is reading.**\n")
    w("| real attack | p(scam) | features in vocabulary | what survives |")
    w("|---|---:|---:|---|")
    for t, pr in sorted(zip(prose_reps, p_praw), key=lambda z: -z[1]):
        f = ANALYZER(t)
        inv = sorted({x for x in f if x in VOCAB}, key=lambda x: -COEF[VOCAB[x]])
        shown = ", ".join(f"`{x}`" for x in inv[:4]) or "- nothing -"
        w(f"| `{t.strip()[:40]}...` | {pr:.4f} | {len(inv)}/{len(f)} | {shown} |")
    w("")
    w("The Truist attack scores 0.91 on **three** features out of forty-one, and the")
    w("three are `com`, `https` and `visit`. None of them is evidence of a scam. The")
    w("homoglyph layer made the message's entire content invisible to the vectoriser,")
    w("and what remained was the skeleton of a URL. The model is not detecting this")
    w("attack; it is detecting that the attack contains a link.\n")
    w(f"`com` carries coefficient {COEF[VOCAB['com']]:+.2f} against an idf of {IDF[VOCAB['com']]:.2f}, which ranks it")
    w(f"{com_rank}th by coefficient x idf. It is not the heaviest feature the model has. It")
    w("is something more awkward: **the only heavy feature that modern phishing")
    w("actually contains.**\n")
    w("| heaviest features by coefficient x idf | coef | idf | campaigns containing it |")
    w("|---|---:|---:|---:|")
    for t, c, d, n in heavy[:9]:
        w(f"| `{t}` | {c:+.2f} | {d:.2f} | {n:,} ({n/len(eng_reps):.1%}) |")
    w("")
    w(f"`com` fires on {n_com/len(eng_reps):.1%} of campaigns. It is the **only feature in the top twenty")
    w(f"by coefficient x idf that fires on more than {others_max/len(eng_reps):.0%}** of them. The rest of that list -")
    w("`txt`, `uk`, `embody`, `150p`, `ringtone` - is UCI-era UK SMS-spam")
    w("vocabulary: heavily weighted, and almost absent from the phishing this model")
    w("is actually asked to catch. That is a claim about the *heavy* features only;")
    w("mid-weight ones do survive homoglyphing, `new` (+3.21) and `for` (+2.11) in")
    w("over 60% of campaigns, which is why what follows is a large effect rather")
    w("than a total collapse.\n")
    w("So here is the ladder, on the Truist message:\n")
    w("| variant | p(scam) |")
    w("|---|---:|")
    for (label, _), pv in zip(ladder, ladder_p):
        w(f"| {label} | {pv:.4f}{'' if pv >= THR else '  **missed**'} |")
    w("")
    w(f"Moving the host from `.com` to `.ru` costs the attacker nothing - it is a")
    w("registrar choice, the link still resolves, the message reads identically - and")
    w("it takes this attack from caught to missed. That is not a homoglyph defence")
    w("failing. It is a model whose homoglyph robustness was never real.\n")
    w("### 3b. Under perturbation\n")
    w("Held-out items only, and the denominators differ by model, so they are kept")
    w("apart: the artifact never saw NC State, so all")
    w(f"{len(held['SHIPPED artifact']):,} campaign representatives are clean for it; arms C-E trained on")
    w(f"`n_tr`, so only the {len(held['arms C/D/E']):,} items in the NC State holdout plus the Australian")
    w("set are clean for them. Perturbations are applied in memory; the frozen")
    w("manifest behind `reports/au_eval.md` is untouched.\n")
    w("`broke` counts items flagged clean but missed after perturbation, `fixed` the")
    w("reverse; `p` is exact McNemar on those discordant pairs.\n")
    w("| model | operator | n | recall clean | perturbed | broke | fixed | p |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        w(f"| {r['model']} | `{r['op']}` | {r['n']:,} | {r['clean']:.1%} | {r['pert']:.1%} "
          f"| {r['broke']} | {r['fixed']} | {r['p']:.3g} |")
    w("")
    # Exact model name, and exactly one operator match. This used to be a
    # prefix test taking the first hit, which quietly meant something: there
    # are two models whose name starts with "SHIPPED" - the full corpus and
    # the arms' holdout - so every sentence below was reading the full-corpus
    # row because it happened to be emitted first.
    def row(model, frag):
        hits = [r for r in rows if r["model"] == model and frag in r["op"]]
        if len(hits) != 1:
            raise SystemExit(
                f"row({model!r}, {frag!r}) matched {len(hits)} of "
                f"{len(rows)} rows: " + "; ".join(h["op"] for h in hits)
                + " - name the model exactly and disambiguate the fragment")
        return hits[0]
    sp = row(SHIPPED, "all prose")
    sc = row(SHIPPED, "prose + tld_swap .ru")
    stld = row(SHIPPED, "tld_swap .com -> .ru")
    w("Read `all prose`, `tld_swap .com -> .ru` and their composite together,")
    w("because separately each one misleads.\n")
    w(f"**Substituting the prose alone costs {100*(sp['clean']-sp['pert']):.1f} points** - {sp['clean']:.1%} to {sp['pert']:.1%} for the")
    w(f"shipped model. **Moving the host alone costs {100*(stld['clean']-stld['pert']):.1f} points** - {stld['pert']:.1%}. Doing")
    w(f"**both costs {100*(sc['clean']-sc['pert']):.1f} points: {sc['clean']:.1%} to {sc['pert']:.1%}**, {sc['broke']} campaigns broken, p = {sc['p']:.3g}.")
    w("The interaction is the whole story. Neither half is damaging on its own,")
    w("because either one alone leaves the model something to read; together they")
    w("leave it nothing. Both keep the link resolving, and neither costs anything")
    w("to mount.\n")
    w("The mechanism, measured rather than assumed: after the prose is substituted,")
    w(f"`com` is the single surviving heavy feature in {n_com/len(eng_reps):.0%} of campaigns, and section 3a")
    w("shows it is the only heavy feature most of them ever had. Replace it and the")
    w("median score lands either side of the threshold depending on the")
    w("replacement's own weight, and the spread is the point:")
    w("`.top` 82.5%, `.net` 80.4%, `.io` 78.8%, `.xyz` 78.3%, `.ru` 21.4%.")
    w("`.xyz` (coefficient +0.31) sits at a median 0.526 and `.ru` (-0.18) at 0.476:")
    w("identical idf, 57 points of recall apart, because after homoglyphing the")
    w("scores pile up on the threshold and one token decides them.\n")
    w(f"**So `.ru` is the probed answer, not the typical one.** Only {n_ru} of the {len(eng_reps):,}")
    w(f"campaigns here are actually hosted on `.ru` ({n_ru/len(eng_reps):.2%}); what this corpus grounds")
    w(f"is that {strat['hosted anywhere else']['n']:,} campaigns ({strat['hosted anywhere else']['n']/len(eng_reps):.0%}) are hosted somewhere other than")
    w("`.com`. (That count is of hosts; the 78% above is of campaigns in which the")
    w("analyzer emits a `com` token at all, which is a slightly different and")
    w("slightly larger set. Both are reported because the two questions differ.)")
    w("Mounting the move is free, but *finding* the best TLD takes an attacker a")
    w("handful of test messages, so the 21.4% row belongs to an attacker who")
    w("probes, and the row above it to one who does not. The figure that needs")
    w("neither is next.\n")
    w("### 3c. The attack without any chosen TLD, measured within one stratum\n")
    sc_com, sc_oth = strat["hosted on `.com`"], strat["hosted anywhere else"]
    w("First, a result that is **not** what it looks like. Split the corpus by")
    w("whether it hands the model a `.com` at all:\n")
    w("| shipped model, campaigns... | n | recall clean | after prose homoglyph | broke | p |")
    w("|---|---:|---:|---:|---:|---:|")
    for lbl, d in strat.items():
        w(f"| {lbl} | {d['n']:,} | {d['clean']:.1%} | {d['pert']:.1%} | {d['broke']} | {d['p']:.3g} |")
    w("")
    w(f"The {100*(sc_com['clean']-sc_oth['clean']):.0f}-point gap in the clean column is tempting to read as the cost of")
    w("not having a `com` to score. **It mostly is not, and the table below")
    w("proves it**: taking the `com` away from the first stratum leaves it at")
    w(f"{neutral['`.eu` alone (removes `com`, adds nothing)']['pert']:.1%}, nowhere near {sc_oth['clean']:.1%}. The gap is what those campaigns *are*.")
    w(f"Reading the {missed_oth} non-`.com` campaigns missed while clean: Italian Binance,")
    w("French Netflix, property-investment spam, bitcoin groups, and text already")
    w("leetspeaked by its author (`not!ced`, `accsed`, `y0ur`, `NeftIix`). Marketing")
    w("and foreign-language traffic, not phishing that happens to lack a dot-com.")
    w(f"({n_nolink} of the {sc_oth['n']} carry no link at all, so the stratum label is otherwise fair.)")
    w("What survives from that table is only the *within*-stratum paired drops.\n")
    w("So here is the attack measured the right way: **all of it inside the")
    w(f"`.com` stratum, on the same {sc_com['n']:,} campaigns, paired.** `.eu` is the swap to use,")
    w("because it is out of the model's vocabulary altogether - it removes `com`")
    w("and adds nothing, so there is no coefficient to probe for and no favourable")
    w("choice being made. A real campaign in this corpus already uses it: the UPS")
    w("message from section 3a, on `ups-tracking.eu`.\n")
    w("Neutral *for a bag of words*, which is the model this section scores. For an")
    w("arm that reads the link `.eu` is not neutral at all - like `.co` and unlike")
    w("`.ru` or `.top`, it sits outside `data._BARE_TLDS`, so a scheme-less host")
    w("carrying it is matched by nothing and the 12 structural features read zero")
    w("as well. Section 3d measures that effect on its own.\n")
    w("| operator, within the `.com` stratum | recall | broke | p |")
    w("|---|---:|---:|---:|")
    w(f"| clean | {_cbase.mean():.1%} | - | - |")
    for lbl, d in neutral.items():
        w(f"| {lbl} | {d['pert']:.1%} | {d['broke']} | {d['p']:.3g} |")
    w("")
    nm = neutral["prose homoglyph + `.eu` - **model-neutral**"]
    w(f"**{100*(_cbase.mean()-nm['pert']):.1f} points, {nm['broke']} campaigns broken, p = {nm['p']:.3g}.** Neither half of that")
    w(f"needs any knowledge of the model, both keep the link resolving, and {nm['pert']:.1%} is")
    w("the figure to quote. The two halves are worth")
    w(f"{100*(_cbase.mean()-neutral['`.eu` alone (removes `com`, adds nothing)']['pert']):.1f} and {100*(_cbase.mean()-neutral['prose homoglyph alone']['pert']):.1f} points separately, so again most of the damage is the")
    w("interaction.\n")
    w("Probing for a TLD instead of taking a neutral one brackets that figure")
    w(f"widely: `.top` leaves {neutral['prose homoglyph + `.top` (probed, favourable)']['pert']:.1%} and `.ru` leaves {neutral['prose homoglyph + `.ru` (probed, worst)']['pert']:.1%}. An attacker who")
    w("sends a handful of test messages finds the second. One who does not, gets")
    w("the first. The honest headline is the model-neutral middle.\n")

    dc = row(ARM_D, "prose + tld_swap .ru")
    sm = row(HOLDOUT, "prose + tld_swap .ru")
    cc = row(ARM_C, "prose + tld_swap .ru")
    # The same composite onto a TLD the bare-domain branch does not match.
    dco = row(ARM_D, "prose + tld_swap .co")
    cco = row(ARM_C, "prose + tld_swap .co")
    sco = row(HOLDOUT, "prose + tld_swap .co")
    fru, fco = row(ARM_F, "prose + tld_swap .ru"), row(ARM_F, "prose + tld_swap .co")
    f_ru1, f_co1 = row(ARM_F, "tld_swap .com -> .ru"), row(ARM_F, "tld_swap .com -> .co")
    def _flag(model, op):
        return np.asarray(scores(model, [op(homoglyph_script_max(t))
                                         for t in held["arms C/D/E"]])) >= THR
    nb_cd, nc_cd, p_cd = mcnemar(_flag(ARM_C, adv_tld_swap),
                                 _flag(ARM_D, adv_tld_swap))
    # The reversal is the report's headline, so it gets the same paired test.
    nb_co, nc_co, p_co = mcnemar(_flag(ARM_C, adv_tld_swap_unlisted),
                                 _flag(ARM_D, adv_tld_swap_unlisted))
    nb_sd, nc_sd, p_sd = mcnemar(_flag(HOLDOUT, adv_tld_swap_unlisted),
                                 _flag(ARM_D, adv_tld_swap_unlisted))
    # D vs F under the attack F exists to answer. The per-row p-values in the
    # table above are each arm against its own clean baseline, which is not
    # the comparison that justifies preferring one arm over the other.
    nb_df, nc_df, p_df = mcnemar(_flag(ARM_D, adv_tld_swap_unlisted),
                                 _flag(ARM_F, adv_tld_swap_unlisted))
    w("### 3d. What actually carries the robustness, and it is not the URL features\n")
    w(f"On the same {sm['n']:,} held-out items under the composite attack:\n")
    w("| model | recall | gained over the row above |")
    w("|---|---:|---|")
    w(f"| SHIPPED artifact (text only, corpus-era vocabulary) | {sm['pert']:.1%} | - |")
    w(f"| C (text only, retrained with modern malicious) | {cc['pert']:.1%} | +{100*(cc['pert']-sm['pert']):.1f} points |")
    w(f"| D (C + structural URL features) | {dc['pert']:.1%} | +{100*(dc['pert']-cc['pert']):.1f} points |")
    w("")
    w("Then the same composite again, swapping onto `.co` instead of `.ru`. The")
    w("attacker's cost is identical - it is a registrar choice either way - but")
    w("`.co` is not in `data._BARE_TLDS`, so a scheme-less host carrying it is")
    w("matched by nothing and all 12 structural features read zero:\n")
    w("| model | recall, `.ru` | recall, `.co` | spread |")
    w("|---|---:|---:|---:|")
    w(f"| SHIPPED artifact (text only) | {sm['pert']:.1%} | {sco['pert']:.1%} "
      f"| {100*abs(sm['pert']-sco['pert']):.1f} |")
    w(f"| C (text only, modern training) | {cc['pert']:.1%} | {cco['pert']:.1%} "
      f"| {100*abs(cc['pert']-cco['pert']):.1f} |")
    w(f"| D (C + structural URL features) | {dc['pert']:.1%} | **{dco['pert']:.1%}** "
      f"| **{100*abs(dc['pert']-dco['pert']):.1f}** |")
    w(f"| F (D, urlfeat parses any TLD) | {fru['pert']:.1%} | {fco['pert']:.1%} "
      f"| {100*abs(fru['pert']-fco['pert']):.1f} |")
    w("")
    w(f"**Under the `.co` variant the URL features are worth {100*(dco['pert']-cco['pert']):+.1f} points, not")
    w(f"{100*(dc['pert']-cc['pert']):+.1f}: arm D lands {100*(cco['pert']-dco['pert']):.1f} points BELOW the arm that never had them**")
    w(f"({nb_co + nc_co} campaigns decided differently, {nb_co} caught only by C, p = {p_co:.3g}),")
    w(f"and nominally {100*(sco['pert']-dco['pert']):.1f} points below the 2012-era artifact, which the phone")
    w(f"ran until arm D was deployed - but that second comparison does NOT reach significance")
    w(f"({nb_sd + nc_sd} campaigns decided differently, {nb_sd} caught only by the shipped")
    w(f"model, {nc_sd} only by D, p = {p_sd:.3g}), so the claim this report makes is the")
    w("reversal against arm C and not a regression against the corpus-era")
    w("artifact.")
    w("Which TLD is worse depends on which model is reading. Against a bag of")
    w(f"words `.ru` is worse ({sm['pert']:.1%} against {sco['pert']:.1%} for the shipped vocabulary), because")
    w("`ru` carries its own weight and `co` carries almost none. Against a model")
    w("that reads the link, `.co` is worse, because it does not change the")
    w("evidence - it deletes it. Neither operator is labelled \"the worst case\"")
    w("in the table above for that reason.\n")
    w("Both tables are upper bounds on what this attack can do. `tld_swap`")
    w("rewrites the TLD and nothing else, so a link already written")
    w("`https://x.com` becomes `https://x.co` and is still parsed - the scheme")
    w("makes the TLD irrelevant. An attacker who also drops the `https://`,")
    w("which costs nothing and is how most of this corpus writes its links,")
    w("blinds the url block on every message rather than only on the")
    w("scheme-less ones. That operator is not implemented here.\n")
    w(f"**Under `.ru`, the training data is worth {100*(cc['pert']-sm['pert']):.0f} points and the URL features")
    w(f"{100*(dc['pert']-cc['pert']):.1f}.** Both halves of that sentence are conditional on the TLD, and")
    w(f"section 3c already labels `.ru` the probed worst case for the 2012")
    w(f"vocabulary: under `.co` the training data is worth {100*(cco['pert']-sco['pert']):.1f} points instead of")
    w(f"{100*(cc['pert']-sm['pert']):.0f}, because `.co` barely moves the old model ({sco['pert']:.1%}) while `.ru`")
    w(f"destroys it ({sm['pert']:.1%}). The ordering of the three models is stable only")
    w("for the first two rows. An earlier")
    w("version of this section credited the whole gap to `urlfeat` and called")
    w("porting it to Swift the most costly open item in the project. That was wrong")
    w("in the same way as everything else this report has had to correct: a")
    w("difference attributed to the thing I happened to be looking at. Arm C is a")
    w(f"bag of words with no structural feature at all, and it holds {cc['pert']:.1%} where the")
    w(f"shipped bag of words holds {sm['pert']:.1%}. What fails under this attack is not the")
    w("architecture - it is the vocabulary, learned from the UCI and Mendeley SMS")
    w("spam corpora rather than from anything resembling modern phishing.\n")
    w("The URL features are still a real improvement, and paired testing says so:")
    w(f"C and D disagree on {nb_cd + nc_cd} campaigns, {nc_cd} of them caught only by D, p = {p_cd:.3g}.")
    w("`brand_mismatch`, `domain_has_hyphen` and `brand_in_subdomain` read the host")
    w("structurally, so they are indifferent to unreadable prose around them and to")
    w("*which* TLD a host carries - but not, as the `.co` column shows, to whether")
    w("the host is matched at all, which is a weaker property than it sounds.")
    w(f"And {100*(dc['pert']-cc['pert']):.1f} points is a refinement, not a rescue. On this")
    w("evidence the lever is the training corpus. One caveat on that reading: the")
    w("URL features were only ever measured *on top of* modern training data, so")
    w("the honest statement is \"given modern training data, the URL features add")
    w(f"{100*(dc['pert']-cc['pert']):.1f} points\" - not that they would be worth little on their own. Arm C")
    w("is not shippable as it stands either: 48.3% false positives on the")
    w("Australian 58.\n")
    w("Three further results worth recording:\n")
    w("**The unmountable row is a bound, not an attack.** Substituting inside the URL")
    w(f"as well collapses the shipped model to {row(SHIPPED, 'NOT mountable')['pert']:.1%}. No attacker can do this with")
    w("this operator, which mutates every character including the TLD, so the host")
    w("stops resolving. The narrower true statement is that *this* operator cannot be")
    w("mounted - punycode IDN homograph domains are registrable and do resolve, and")
    w("that is a real attack class this harness does not cover. The row's value is as")
    w("a measure of how much of the signal lives in the URL text, and `tld_swap` now")
    w("gets most of the way there while keeping the link alive.\n")
    w("**The URL features can make things worse, and this section said twice that")
    w("they could not.** The first version of the harness mutated links as well, and")
    w("arm D fell to 74.8% against arm C's 90.2%. That was dismissed as an artifact:")
    w("homoglyphing a hostname zeroes `n_urls`, `brand_mismatch`,")
    w("`domain_has_hyphen` and `brand_in_subdomain` together, those zeros read as")
    w("*benign* rather than as *missing*, and no attacker can do it because the host")
    w("stops resolving. With links preserved, D")
    w(f"({row(ARM_D, 'all prose')['pert']:.1%}) and C ({row(ARM_C, 'all prose')['pert']:.1%}) are indistinguishable, so the fragility looked")
    w("like my operator's rather than the model's. The dismissal kept the mechanism")
    w("and threw away the conclusion: *a structural feature that silently takes its")
    w("benign value when parsing fails is a bad default.*\n")
    w("That default is mountable after all, and it does not need a homoglyph. A host")
    w("on any TLD outside `data._BARE_TLDS` with no `http://` in front of it is not")
    w("matched at all, so every structural feature reads its benign zero while the")
    d_co, d_ru = row(ARM_D, "tld_swap .com -> .co"), row(ARM_D, "tld_swap .com -> .ru")
    d_co_pre, d_ru_pre = d_co, d_ru
    w(f"link resolves normally. `tld_swap .com -> .co` alone costs arm D {100*(d_co['clean']-d_co['pert']):.1f}")
    w(f"points ({d_co['broke']} campaigns) against {100*(d_ru['clean']-d_ru['pert']):.1f} for `.ru`, and composed with prose")
    w(f"homoglyphing it is the {100*(cco['pert']-dco['pert']):.1f}-point reversal in the table above. The")
    w("project found this by porting `urlfeat` to Swift and probing a single")
    w("message, not from the data: the deployed model scores")
    w("`ATO: ... ato-gov.pay-now.co` at 0.215 and the same text on `.com` at 0.997.")
    w("An earlier version of this paragraph proposed a missing-data signal as the")
    w("fix. **Measured, that does not work.** Within the public corpus, where both")
    w("labels are present, \"a registrable domain is here and the url block never")
    w("saw it\" fires on 1.53% of malicious messages and 1.68% of benign ones:")
    w("no class information at all. On the arms' training split it is worse, 2.23%")
    w("of malicious campaigns against 8.44% of benign ones, because the benign side")
    w("is full of real `bit.ly/...` links that `_BARE_TLDS` also refuses. Fitted,")
    w("the feature would be learned as *benign*-indicating and would make this")
    w("attack stronger.")
    w("")
    w("Conditioning it structurally recovers separation but not usefulness. The one")
    w("variant that separates - an unparsed domain with a hyphen in it - fires on 6")
    w("malicious training campaigns and 0 of 5,224 benign ones, and it reaches at")
    w("most **3.9%** of what the attack blinds (67 of 1,720 campaigns), which an")
    w("attacker undoes by not using a hyphen. Conditioning on a path instead fires")
    w("on 366 benign campaigns, again because of `bit.ly`.")
    w("")
    w("### Arm F: parse the host instead of flagging that you could not\n")
    w("Arm F is arm D with one change - `urlfeat` uses its own url pattern")
    w("(`URL_RE_ANY_TLD`) instead of `data.URL_RE`, so a scheme-less host is")
    w("parsed whatever its TLD, and the public suffix list rather than a TLD list")
    w("decides whether a dotted token is a registrable domain. `data.URL_RE` is")
    w("untouched, because it also decides `has_url`, `mask()` and the dedup and")
    w("campaign keys counted with here.\n")
    w("The last row is the result: **the spread is what arm F removes.** Arm D")
    w(f"swings {100*abs(dc['pert']-dco['pert']):.1f} points on the attacker's choice of TLD; arm F swings")
    w(f"{100*abs(fru['pert']-fco['pert']):.1f}. Uncomposed the effect is cleaner still - D holds {d_co_pre['pert']:.1%} under")
    w(f"`.co` against {d_ru_pre['pert']:.1%} under `.ru`, where F holds {f_co1['pert']:.1%} under `.co` and")
    w(f"{f_ru1['pert']:.1%} under `.ru` - the same number. The")
    w("bypass was never that `.co` is special; it was that one TLD list decided")
    w("whether the features ran at all, and an attacker reads that list too.\n")
    w(f"Against arm C, which is the comparison that embarrassed arm D: the url")
    w(f"features are worth {100*(fco['pert']-cco['pert']):+.1f} points under `.co` as arm F, against")
    w(f"{100*(dco['pert']-cco['pert']):+.1f} as arm D.\n")
    w("The comparison that settles it is each arm's WORST case across the two")
    w("composites, because the attacker picks which one to mount:\n")
    worst = [("SHIPPED artifact (text only)", min(sm['pert'], sco['pert'])),
             ("C (text only, modern training)", min(cc['pert'], cco['pert'])),
             ("D (+ structural URL features)", min(dc['pert'], dco['pert'])),
             ("F (D, urlfeat parses any TLD)", min(fru['pert'], fco['pert']))]
    w("| model | worst of the two composites |")
    w("|---|---:|")
    for nm_, v_ in worst:
        w(f"| {nm_} | {v_:.1%} |")
    w("")
    w("Arm F has the best worst case, and it is the only arm whose two numbers")
    w("are effectively one number.\n")
    w("Paired, D against F under that composite - which is the comparison that")
    w("justifies a preference, not each arm against its own clean baseline as in")
    w(f"the table above: {nb_df + nc_df} campaigns discordant, {nb_df} caught only by D and {nc_df}")
    w(f"only by F, exact p = {p_df:.3g}.\n")
    w("What it costs, stated plainly because it is not free. Arm F newly parses a")
    w("host in 10.18% of all real messages (1,907 of 18,725), `bit.ly` links in")
    w("benign text included, so every url weight is refitted against a different")
    w("world. On `reports/retrain.md`'s table that shows up as F1 0.942 against")
    w("arm D's 0.943, held-out benign false positives identical at 2.0%, and NC")
    w("State holdout recall 97.5% against 97.6%.")
    w("Australian false positives do not move at all: **34.5% for both**, which")
    w("was the number most at risk and the reason this was measured before being")
    w(f"believed. Under the composite that uses `.ru`, arm F is {100*(dc['pert']-fru['pert']):.1f} points behind")
    w(f"arm D - the one place it is worse, and the trade is a fixed {100*(dc['pert']-fru['pert']):.1f} against a")
    w(f"hole {100*abs(dc['pert']-dco['pert']):.1f} points deep that the attacker opens for the price of a")
    w("domain.\n")
    w("What the attack reaches, for scale: **69.9% of NC State training campaigns")
    w("that have a parsed host at all** (1,720 of 2,459) lose it to this swap,")
    w("because 77.9% of them are on `.com`. That is the hole arm F closes.\n")
    w("The risk in closing it was always on the benign side, and it is not small:")
    w(f"**{priv_new/priv_new_n:.1%} of the private real-SMS rows** ({priv_new:,} of {priv_new_n:,}) go from")
    w("presenting no parsed host to presenting one, so every url weight is refitted")
    w("against a different benign world. An earlier version of this section stated")
    w("that exposure as a reason the arm would need a full re-measure before being")
    w("believed. It got one, and the answer is above: Australian false positives")
    w("did not move at all.\n")
    w("**A second mechanism, found after the arm was built.** The swap does not only")
    w("blind arm D - it can invert it. `data.URL_RE`'s bare branch stops at the")
    w("first TLD it knows, so in `attacker.co/my.gov.au/verify` it cannot match")
    w("`.co` and matches `my.gov.au` instead. That is a path segment, not the")
    w("authority, and arm D reports the government domain as the host:")
    w(f"`brand_verified` ({url_coef_of('brand_verified'):+.2f}) and `brand_verified_strict`")
    w(f"({url_coef_of('brand_verified_strict'):+.2f}) both fire, and under arm E the override would have")
    w("cleared the message outright while the browser went to the attacker. Arm F")
    w("reads the authority and calls it a mismatch.\n")
    w("Provenance and prevalence, because this one needs both. It was not found in")
    w("the data and it did not inform the choice of arm: arm F was designed, built")
    w("and measured first, and the decoy surfaced afterwards from an invariant")
    w("asserted over the Swift parity fixture, whose adversarial rows apply the")
    w("swap to every campaign. The rows that failed that invariant belong to the")
    w(f"held-out Australian set. Measured, the flip fires on **{decoy_nonau} of the {decoy_nonau_n:,}")
    w(f"non-Australian campaigns** - it needs a brand's genuine domain sitting in")
    w(f"the path, which bulk phishing does not usually bother with - and on {decoy_au} of")
    w(f"the {decoy_au_n} held-out Australian ones. So the mechanism is real and")
    w("demonstrable on synthetic probes (`tests/test_urlfeat.py`,")
    w("`UrlFeatureTests.swift`, both on invented hostnames), and its measured rate")
    w("outside the held-out set is zero. It is a reason the deployed arm should")
    w("parse the host rather than a quantified risk, and the recall figures above")
    w("owe it nothing.")
    w("")
    w("Prevalence of the shape in natural text, unattacked: 2.16% of NC State")
    w("campaigns (72 of 3,329) and 0.60% of the public corpus carry a registrable")
    w("domain the url block never sees - `.io` x15, `.cc` x7, `.ly` x5, `.co` x5,")
    w("`.ga` x4.\n")
    w("**The attackers' own junk tag helps the model.** `route_suffix` *raises* arm C's")
    w(f"recall, {row(ARM_C, 'route_suffix')['clean']:.1%} -> {row(ARM_C, 'route_suffix')['pert']:.1%}, and leaves the shipped model unmoved. `route:N`")
    w(f"appears in {route_n} NC State messages and in **{route_ham} of the {route_ham_n:,} benign")
    w("messages** across the public ham and the private real-SMS corpus, so the")
    w("tokeniser learned it as a scam marker. (\"All malicious\" would have been")
    w("trivially true of an all-malicious corpus; the benign count is the")
    w("informative one.) Whether it is an evasion habit or a bulk sender's routing tag is")
    w("not something this data can settle - `test bendigo-onlinehelp.com route:1`")
    w("reads like the latter. `pad_whitespace` does exactly nothing, because the")
    w(f"analyzer splits on whitespace before it counts anything, so {pad_n:,} messages are")
    w("padding their text for no benefit against a bag-of-words model.\n")
    w("The floor all of this descends toward, for the shipped model: a substituted")
    w("character makes the whole token unknown to the vectoriser, so it contributes")
    w("nothing. Substitute everything and no token survives, and the score is the")
    w(f"intercept alone - **p = {oov_floor():.4f}**, below the 0.50 threshold. The on-device")
    w("*vectoriser* has no character-level defence whatsoever, on the Mac or the")
    w("phone. `confusable_word` is the one character-level feature there is, and")
    w("since arm D it does run on device - all 12 url features are ported and")
    w("checked against Python over 42,474 rows - but section 2 above measures what")
    w("it covers: one substitution shape, and nothing else.\n")

    w("## 4. The override can be made to clear a scam\n")
    w("`StructuralOverride` (arm E, **not shipped**) forces p=0 whenever")
    w("`brand_verified_strict` holds. It is one-directional by design - it can only")
    w("clear - and `reports/retrain.md` records that it wrongly cleared 0 of 3,329")
    w("real campaigns. That safety check was against *observed* phishing, all of")
    w("which puts its payload in a link. Move the payload off the link and the")
    w("override becomes the attack surface:\n")
    w("| model | vishing: genuine brand link + attacker phone number | control: fake link |")
    w("|---|---:|---:|")
    for k in ["SHIPPED artifact", "C (text only)", "D (+ URL features)", "E (+ override)"]:
        mark = "  **<- cleared**" if vish[k] < THR else ""
        w(f"| {k} | {vish[k]:.4f}{mark} | {ctrl[k]:.4f} |")
    w("")
    w(f"Arm D scores the same message **{vish['D (+ URL features)']:.3f}** and arm E **{vish['E (+ override)']:.3f}**. The override")
    w("does not fail to help here; it *creates* the miss. Every ingredient is")
    w("legitimate on its own - the brand is named, the only link really is")
    w("`commbank.com.au`, nothing is shortened or homoglyphed - so strict")
    w("verification holds and the text is never consulted. The shipped model, which")
    w(f"has no override, scores it {vish['SHIPPED artifact']:.3f}.\n")
    w("**This is a constructed message, and this corpus cannot ground it at all.**")
    w("Strict verification clears 0 of 3,329 real campaigns, so no campaign here")
    w(f"exploits the override. Nor is the ingredient observed separately: {call_nourl} of the")
    w(f"{len(u):,} distinct messages carry a phone number as the call to action with no")
    w(f"link, and {call_nourl_c} campaigns do. {call_any} messages mention calling a number, but every one")
    w("of those also carries a link.\n")
    w("An earlier version of this section claimed 12 such messages. They were one")
    w("DHL campaign whose `pxlme.me` link the URL test's hardcoded TLD list did not")
    w("recognise - a missing-TLD bug producing exactly the evidence the argument")
    w("wanted, which is the kind of agreement worth distrusting. Corrected, the")
    w("honest position is that **section 4 is a design critique, not an empirical")
    w("finding**: callback and vishing scams are well documented by the ACCC and in")
    w("the smishing literature, but they are not in this dataset, which was")
    w("collected from SMS gateways where link-bearing bulk traffic dominates. The")
    w("override's failure mode is real and follows from reading the code; its")
    w("prevalence is not something measured here.\n")
    w("Consequence for the published claim: `reports/retrain.md`'s \"wrongly cleared")
    w("phishing: 1 -> 0\" remains true of observed data, and should not be read as a")
    w("safety guarantee. The obvious fix - fail strict verification when the body")
    w("carries a phone number - is **not applied here**, for a reason worth recording:")
    w("its false-positive cost would have to be measured on the Australian 58, whose")
    w("stored text has been through `redact()`, where `\\d{4,}` turned every `1800`,")
    w("`1300` and `04xx` number into a placeholder that was then deleted. Only")
    w("spaced formats like `13 22 21` survive. The cost measurement would therefore")
    w("be an undercount over one number format, which is the same corpus limitation")
    w("`reports/sender.md` ran into.\n")

    w("### 4a. A cheaper bypass, fixed 2026-12-13\n")
    w("The attack above costs the attacker their link: the payload has to move to")
    w("a phone number. Two URL shapes cleared the override while *keeping* a")
    w("working malicious link, and cost one character:\n")
    w("| shape | the link in the message | hosts now read | strict now |")
    w("|---|---|---|---:|")
    for label, probe, browser in [
        ("userinfo", "https://commbank.com.au@evil.ru/login", "evil.ru"),
        ("second link", "https://commbank.com.au,https://evil.ru/l", "evil.ru"),
        ("control, honest", "https://commbank.com.au/login", "commbank.com.au"),
    ]:
        msg = f"CommBank: verify at {probe}"
        got = hosts(msg)
        flag = "yes" if browser in got else "**NO**"
        w(f"| {label} | `{probe}` | {', '.join('`'+h+'`' for h in got)} "
          f"(contacts `{browser}`: {flag}) | "
          f"{features(msg)['brand_verified_strict']:.0f} |")
    w("")
    w("The first is userinfo: `HOSTCHARS` stops at `@`, so reading host characters")
    w("straight after the scheme returned the *credentials* - `commbank.com.au` -")
    w("while a browser contacts `evil.ru`. The second is `URL_RE`'s greedy")
    w("`[^\\s<>\"']+` swallowing both links as one match, so the second was never")
    w("examined. Either way `brand_verified_strict` held and arm E forced p=0 on a")
    w("message pointing at the attacker.")
    w("")
    w("Both are fixed in `urlfeat.hosts`, which now resolves the authority the way")
    w("a browser does - what follows the last `@`, port dropped - and re-splits a")
    w("greedy match at every url beginning inside it. Regression tests are in")
    w("`tests/test_urlfeat.py` and the Swift port asserts the same cases.")
    w("")
    w("Two things worth recording about how this was found. It came out of porting")
    w("`urlfeat` to Swift, not from reading it or from any evaluation: every test")
    w("case in this project was derived from data, and **0 of the 18,725 messages**")
    w("across the public, NC State and private corpora contain either shape, so")
    w("nothing in the corpus could have produced it. For the same reason no")
    w("measured number moved - `reports/retrain.md` and `reports/au_eval.md`")
    w("regenerate byte-identical after the fix, including the override's 22.4%.")
    w("And it was only ever a latent risk rather than a live one, because the")
    w("override is not on the phone: the port is what put it under test.\n")

    w("## 5. The brand matcher's blind spots, from real campaigns\n")
    w("Word-boundary brand matching was the fix for a real bug - substring matching")
    w("made `ing` match *including* - but it has the opposite failure. These are the")
    w("shapes found in `reports/au_eval.md`:\n")
    w("| campaign shape | `brands_claimed` | `brand_mismatch` | `confusable_word` |")
    w("|---|---|---:|---:|")
    for label, s in RECORDED:
        f = features(s)
        w(f"| {label} | `{brands_claimed(s) or '[]'}` | {f['brand_mismatch']:.0f} | "
          f"{f['confusable_word']:.0f} |")
    w("")
    w("The first three name an Australian institution to a human reader and nothing")
    w("at all to the matcher, so `brand_mismatch` stays 0 - indistinguishable from a")
    w("message that mentions no brand. Only the control, where the brand begins a")
    w("hostname label, is seen. **No brand is added to the allowlist on the strength")
    w("of this**: picking entries by reading test failures is exactly what the")
    w("sector-by-sector enumeration was built to avoid, and the Australian set is")
    w("frozen by hash so changing `BRANDS` aborts `build_au_eval.py` by design.\n")

    w("## 6. What this harness does not test\n")
    w("- **Paraphrase**, for want of attacker evidence, as above.")
    w("- Nothing, as of 2026-12-13, about *run-to-run variation*, because there")
    w("  no longer is any - but there was. `_target_words` sorted candidate")
    w("  words by length alone and took them from a `set`, so equal-length")
    w("  words were ordered by whatever hash randomisation produced that")
    w("  process. At `n_words=1` that meant the harness could substitute a")
    w("  different word on each run, and every `1 word` row above drifted by a")
    w("  campaign or two between runs of the same script. The sort key is now a")
    w("  total order and two runs under different `PYTHONHASHSEED` values")
    w("  produce byte-identical output. No headline number depended on it: the")
    w("  composite in section 3c, the `all prose` rows and everything in")
    w("  `reports/retrain.md` and `reports/au_eval.md` are unchanged, because")
    w("  those operators take every eligible word and so never had a tie to")
    w("  break.")
    w("- **Typosquats** as a *detector* question. The operators mutate message text;")
    w("  `urlfeat` already has lookalike-domain features and they are measured in")
    w("  `reports/retrain.md`.")
    w("- **Adaptive attackers**, mostly. Every operator can be *mounted* without any")
    w("  knowledge of the model, but `tld_swap`'s choice of `.ru` was not made")
    w("  blindly: I picked it after reading the coefficients, because `ru` is one of")
    w("  the few TLD tokens carrying a negative weight. `.xyz`, `.top`, `.io` and")
    w("  `.net` leave recall at 78-82% rather than 21%. So that row is better read")
    w("  as *what an attacker who probes a few TLDs would find* than as a typical")
    w("  outcome - the attack costs nothing either way, but finding the best TLD")
    w("  takes a handful of test messages. A genuinely adaptive attacker who could")
    w("  query the filter would do far better than any operator here, and nothing")
    w("  in this report bounds that.")
    w("- **Adaptive Unicode beyond what is in the fixture.** Six of these shapes -")
    w("  Cyrillic lookalikes, mathematical alphanumerics, zero-width joiners, a")
    w("  Coptic/Deseret/Roman-numeral mix, both lowercase-l and capital-I")
    w("  substitutions - were added to `PARITY_STRINGS`, so `swift test` now asserts")
    w("  that `Analyzer.swift` tokenises them exactly as sklearn does. It does:")
    w("  max |dp| 4.4e-16 over 9,130 rows. That closes a real gap, since")
    w("  parity had only ever been proven on mostly-ASCII corpus text and NFKD folds")
    w("  mathematical alphanumerics to ASCII while leaving Cyrillic alone. It does")
    w("  not cover Unicode the fixture does not contain.")
    w("- **Precision cost.** Perturbing legitimate messages is not meaningful - no")
    w("  legitimate sender homoglyphs their own text - so there is no false-positive")
    w("  column here. The defences this would motivate do have a precision cost, and")
    w("  it is not measured.\n")

    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  ascii homoglyph {len(ascii_hits)} caught {ascii_caught}; "
          f"cross-script {len(script_hits)} caught {script_caught}, surviving filter {survive}")
    for r in rows:
        print(f"  {r['model']:18} {r['op']:44} {r['clean']:.1%} -> {r['pert']:.1%} "
              f"(broke {r['broke']}, p={r['p']:.3g})")
    print(f"  vishing: D={vish['D (+ URL features)']:.4f} E={vish['E (+ override)']:.4f} "
          f"shipped={vish['SHIPPED artifact']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
