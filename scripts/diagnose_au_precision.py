"""Why the retrained model still junks half the legitimate Australian messages.

`reports/retrain.md` records arm C flagging 48.3% of the hand-checked Australian
benign set, and the README carried the open item "Australian benign data in
training - 58 hand-checked messages is enough to measure the failure, not to
fix it". That phrasing assumed the problem was quantity. It is not: this script
locates the cause, and it turns out to be the *provenance* of the received SMS
that ARE in the benign class.

Three candidate explanations are tested and two are killed:

  - brand-naming      - no effect at all (Fisher p = 1.00)
  - links alone       - 678 held-out benign messages WITH links flag at 1.6%
  - corpus provenance - 70.1% of the 4,196 received benign messages come from
                        TRAI-format Indian sender IDs, so the model's
                        acquitting features are Indian-specific: adding seven
                        Indian tokens to an untouched Australian message
                        clears all 22 false positives, where seven Australian
                        institution names clear 4

No verbatim message text is written to the report: the private corpus is
gitignored and not redistributable, so only counts and feature names appear.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Sender-brand tokens -> category labels. The acquitting features this report
# ranks are the brands the benign class is made of, and that class is one
# corpus owner's received SMS, so printing them names that person's telco and
# bank. The
# map lives under data/raw/ (gitignored) with the rest of the private corpus;
# the coefficients and document counts are published unchanged, because what
# the finding needs is that three mobile networks and a bank carry strong
# benign weight and appear in none of the Australian false positives - not
# which ones they are.
#
# Absent, this script ABORTS rather than falling back to printing the names.
# A privacy default that depends on a file being present is not a default.
BRAND_LABELS = ROOT / "data/raw/personal/brand_labels.json"


def _brand_labels():
    if not BRAND_LABELS.exists():
        raise SystemExit(
            f"{BRAND_LABELS} is missing. It maps the private corpus's sender\n"
            "brands to category labels; without it this report would name them.\n"
            "See the docstring in this file."
        )
    d = json.loads(BRAND_LABELS.read_text())
    return d["labels"], d["india_probe_tokens"]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("rx", ROOT / "scripts/retrain_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

from smishguard.data import dedup, load_all  # noqa: E402
from smishguard.model import build, build_with_url_features  # noqa: E402
from smishguard.sender import brands_claimed  # noqa: E402
from smishguard.shipped import score_shipped  # noqa: E402
from smishguard.split import grouped_split  # noqa: E402
from smishguard.urlfeat import AU_BRANDS  # noqa: E402

OUT = ROOT / "reports" / "au_precision.md"
POS, SEED, THR = rx.POS, rx.SEED, rx.THR

URL = re.compile(r"(?:https?://|www\.)|\b[a-z0-9-]{2,}\.[a-z]{2,}(?:/|\b)", re.I)
# Indian sender IDs under TRAI's header scheme: <operator>-<header>.
TRAI = re.compile(r"^[A-Z]{2}-[A-Z0-9]{5,7}$")
# The opt-out language Australia's Spam Act 2003 effectively requires of
# commercial senders. LOOSE is the vocabulary; TIGHT tries to catch an actual
# instruction rather than a passing mention.
LOOSE = re.compile(r"(?:\bstop\b|\bunsubscribe\b|\bopt[- ]?out\b|\breply\b"
                   r"|\bcontact us\b|\bcall us\b)", re.I)
TIGHT = re.compile(r"(?:(?:reply|txt|text|sms|send)\s+['\"]?(?:stop|no)['\"]?\b"
                   r"|\bstop\s+to\s+(?:opt|unsub|\d)|\bunsubscribe\b"
                   r"|\bopt[- ]?out\b|\bto\s+opt\s+out\b)", re.I)
INDIA = re.compile(r"\b(?:UPI|Aadhaar|GSTIN?|IMPS|NEFT|RuPay)\b", re.I)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact on [[a,b],[c,d]]. The right test at this n."""
    n, r1, r2, c1 = a + b + c + d, a + b, c + d, a + c
    pr = lambda x: (math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1))  # noqa: E731
    p0 = pr(a)
    return sum(pr(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1)
               if pr(x) <= p0 + 1e-12)


def main() -> int:
    L: list[str] = []
    w = L.append

    LABELS, IND_PROBE = _brand_labels()

    def shown(feat: str) -> str:
        """What the report prints for a feature: a label for a brand token."""
        return LABELS.get(feat, feat)

    priv = rx.add_semantic_groups(rx.load_private())
    au = priv[priv["au"]]
    rest = priv[~priv["au"] & ~priv["marketing"]]
    p_tr, p_te = grouped_split(rest, test_size=0.2, seed=SEED)
    corpus = dedup(load_all())
    c_tr, _ = grouped_split(corpus, test_size=0.2, seed=SEED)
    ncsu = rx.load_ncsu()
    n_tr, _ = grouped_split(ncsu, test_size=0.2, seed=SEED, group_col="campaign")
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)
    train = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)
    y = (train["label"] == POS).astype(int)

    C = build().fit(train["text"], y)
    D = build_with_url_features().fit(train["text"], y)
    au_txt = au["text"].tolist()
    models = {
        # Was on the phone until 2026-12-14; arm D replaced it.
        "artifacts/model.json (ex-shipped)": np.asarray(score_shipped(au_txt)) >= THR,
        "C (+ modern malicious)": C.predict_proba(au_txt)[:, 1] >= THR,
        "D (+ URL features)": D.predict_proba(au_txt)[:, 1] >= THR,
    }

    w("# Why the Australian false positives survive retraining\n")
    w("_Generated by `scripts/diagnose_au_precision.py`. Threshold "
      f"{THR:.2f}. No verbatim message text: the private corpus is gitignored "
      "and not redistributable._\n")
    w("`reports/retrain.md` records arm C flagging **48.3%** of the "
      f"{len(au)} hand-checked legitimate Australian messages. The open item in the")
    w("README used to read \"58 hand-checked messages is enough to measure the")
    w("failure, not to fix it\", which assumed the problem was that there are too")
    w("few real benign examples. There are not too few: the model trains on")
    w(f"**{len(p_tr):,}** real received SMS. They are from the wrong country, and")
    w("the features that acquit them do not generalise. That is this report.\n")
    w("The denominators below are not interchangeable, so they are named once")
    w(f"here. Arm C's benign class is **{int((y == 0).sum()):,}** rows: "
      + ", ".join(f"{int(v):,} {k}" for k, v in
                  train[y == 0]["source"].value_counts().items())
      + f". Only the {len(p_tr):,} received messages (`p_tr`) are modern bulk SMS; the rest is")
    w(f"legacy ham. **{len(p_te):,}** more are held out from the same pool (`p_te`), and the")
    w(f"private corpus holds **{len(priv[~priv['au']]):,}** non-Australian benign messages altogether, the")
    w(f"difference being {int(priv['marketing'].sum()):,} marketing messages excluded from training.")
    w("Sections 1-3 score `p_tr` and `p_te`; section 4 counts corpus")
    w("composition, so it uses the larger figure, marketing included.\n")

    # ---- 1. not brand-naming, not links ------------------------------------
    w("## 1. It is not brand-naming, and it is not links on their own\n")
    strata = {
        "names any allowlisted brand": np.array([bool(brands_claimed(t)) for t in au_txt]),
        "names an Australian brand": np.array(
            [bool(set(brands_claimed(t)) & AU_BRANDS) for t in au_txt]),
        "contains a link": np.array([bool(URL.search(t)) for t in au_txt]),
    }
    w(f"Within the {len(au)}, split by each candidate. Fisher exact, which is the")
    w("right test at this n:\n")
    w("| model | split | flagged when true | when false | p |")
    w("|---|---|---|---|---:|")
    for mname, fp in models.items():
        for sname, m in strata.items():
            a, b = int(fp[m].sum()), int(m.sum() - fp[m].sum())
            c, d = int(fp[~m].sum()), int((~m).sum() - fp[~m].sum())
            w(f"| {mname} | {sname} | {a}/{a+b} = {a/max(1,a+b):.1%} | "
              f"{c}/{c+d} = {c/max(1,c+d):.1%} | {fisher(a,b,c,d):.3g} |")
    w("")
    fpC = models["C (+ modern malicious)"]
    mau = strata["names an Australian brand"]
    a, b = int(fpC[mau].sum()), int(mau.sum() - fpC[mau].sum())
    c, d = int(fpC[~mau].sum()), int((~mau).sum() - fpC[~mau].sum())
    w(f"**Brand-naming does nothing**: for arm C, {a/max(1,a+b):.1%} against {c/max(1,c+d):.1%}, p = "
      f"{fisher(a,b,c,d):.3g}. That retires a")
    w("long-standing guess, and it is consistent with `reports/retrain.md`'s")
    w("finding that widening the brand allowlist changed nothing - the")
    w("discriminator was never the brand.\n")
    mlink = strata["contains a link"]
    a, b = int(fpC[mlink].sum()), int(mlink.sum() - fpC[mlink].sum())
    c, d = int(fpC[~mlink].sum()), int((~mlink).sum() - fpC[~mlink].sum())
    w(f"Links look decisive - {a/(a+b):.1%} against {c/(c+d):.1%}, p = {fisher(a,b,c,d):.3g} - but that is")
    w("a within-set comparison, and it does not survive being taken outside:\n")
    rows = [
        ("private benign, in training (in-sample)", p_tr["text"].tolist()),
        ("private benign, held out, same pipeline", p_te["text"].tolist()),
        (f"the Australian {len(au)} (held out)", au_txt),
    ]
    w("| arm C on... | has a link | n | flagged | 95% CI |")
    w("|---|---|---:|---:|---|")
    for name, txt in rows:
        fp_ = C.predict_proba(txt)[:, 1] >= THR
        m_ = np.array([bool(URL.search(t)) for t in txt])
        for lbl, sel in [("yes", m_), ("no", ~m_)]:
            k, n = int(fp_[sel].sum()), int(sel.sum())
            lo, hi = wilson(k, n)
            w(f"| {name} | {lbl} | {n:,} | {k/max(1,n):.1%} | [{lo:.1%}, {hi:.1%}] |")
    fp_te = C.predict_proba(p_te["text"].tolist())[:, 1] >= THR
    m_te = np.array([bool(URL.search(t)) for t in p_te["text"]])
    held_linked = fp_te[m_te].mean()
    w("")
    w(f"**{int(m_te.sum()):,} held-out benign messages that contain a link flag at {held_linked:.1%}.**")
    w("Same model, same pipeline, same held-out status, links present. So a link")
    w("is not what sinks the Australian messages; something about those messages")
    w("makes the link fatal.\n")

    # ---- 2. attribution ----------------------------------------------------
    w("## 2. What the model is reading\n")
    vec, clf = C.named_steps["tfidf"], C.named_steps["clf"]
    coef, names = clf.coef_[0], np.array(vec.get_feature_names_out())
    b0 = float(clf.intercept_[0])
    au_link = [t for t in au_txt if URL.search(t)]
    fps = [t for t, p in zip(au_link, C.predict_proba(au_link)[:, 1]) if p >= THR]
    ham_link = [t for t in p_te["text"].tolist() if URL.search(t)]

    def contrib(texts):
        X = vec.transform(texts)
        tot, seen = collections.Counter(), collections.Counter()
        for i in range(X.shape[0]):
            r = X.getrow(i)
            for j, v in zip(r.indices, r.data):
                tot[names[j]] += v * coef[j]
                seen[names[j]] += 1
        return tot, seen, X.shape[0]

    cf, sf, nf = contrib(fps)
    ch, sh, nh = contrib(ham_link)
    w(f"Per-feature contribution to the margin, averaged over the {nf} false")
    w(f"positives, against the same features in the {nh} held-out benign messages")
    w("with links that arm C gets right:\n")
    w("| feature | coef | mean contribution, the FPs | in n of "
      f"{nf} | mean, the {nh} correct | in n of {nh} |")
    w("|---|---:|---:|---:|---:|---:|")
    for feat, tot in sorted(cf.items(), key=lambda kv: -kv[1])[:14]:
        j = int(np.where(names == feat)[0][0])
        w(f"| `{feat}` | {coef[j]:+.2f} | {tot/nf:+.4f} | {sf[feat]} | "
          f"{ch.get(feat,0)/nh:+.4f} | {sh.get(feat,0)} |")
    w("")
    URLISH = {"com", "http", "https", "www", "au", "net", "org", "co", "link", "click"}

    def split_margin(texts):
        X = vec.transform(texts)
        u = o = 0.0
        for i in range(X.shape[0]):
            r = X.getrow(i)
            for j, v in zip(r.indices, r.data):
                tok = names[j]
                if any(t == tok or tok.startswith(t + " ") or tok.endswith(" " + t)
                       for t in URLISH):
                    u += v * coef[j]
                else:
                    o += v * coef[j]
        return u / X.shape[0], o / X.shape[0]

    uf, of_ = split_margin(fps)
    uh, oh = split_margin(ham_link)
    w("| | intercept | URL-ish tokens | everything else | total | p(scam) |")
    w("|---|---:|---:|---:|---:|---:|")
    for lbl, u_, o_ in [(f"the {nf} false positives", uf, of_),
                        (f"the {nh} correct benign", uh, oh)]:
        m_ = b0 + u_ + o_
        w(f"| {lbl} | {b0:+.3f} | {u_:+.3f} | {o_:+.3f} | {m_:+.3f} | "
          f"{1/(1+math.exp(-m_)):.3f} |")
    w("")
    w(f"Two things differ. URL-ish tokens contribute {uf/max(uh,1e-9):.1f}x more on the false")
    w(f"positives. But the larger swing is everything else: {of_:+.3f} against {oh:+.3f}, a")
    w(f"gap of {of_-oh:.2f}. The non-URL content of the correct benign messages actively")
    w("argues *benign*; the non-URL content of the Australian ones argues *scam*.\n")
    # --- 2a. the opt-out vocabulary, priced against the whole vocabulary ---
    w("Part of that is the opt-out and contact boilerplate of legitimate")
    w("commercial SMS. Ranking every feature by coefficient x idf, which is")
    w("what the model can actually bring to bear on a message:\n")
    GENERIC = ["stop", "text", "call", "reply"]
    EXPLICIT = ["reply stop", "unsubscribe", "opt out", "call us", "contact us"]
    _ix = {n_: j_ for j_, n_ in enumerate(names)}
    _idf = vec.idf_
    _prod = coef * _idf
    _order = np.argsort(-_prod)
    _rank = {names[j_]: r_ + 1 for r_, j_ in enumerate(_order)}
    w("| token | coef | coef x idf | rank of "
      f"{len(names):,} |")
    w("|---|---:|---:|---:|")
    for t in GENERIC + EXPLICIT:
        if t in _ix:
            jj = _ix[t]
            w(f"| `{t}` | {coef[jj]:+.2f} | {_prod[jj]:+.2f} | {_rank[t]:,} |")
    w("")
    _g_ranks = [_rank[t] for t in GENERIC if t in _ix]
    _e_ranks = [_rank[t] for t in EXPLICIT if t in _ix]
    UNSUB = ["reply stop", "unsubscribe", "opt out"]
    w(f"The generic words sit in the top {max(_g_ranks)} features of "
      f"{len(names):,}. The three terms that")
    w("actually mark an unsubscribe facility sit far lower - ranks "
      + ", ".join(f"`{t}` {_rank[t]:,}" for t in UNSUB if t in _ix) + " - and")
    w("the two contact phrases are not positive evidence at all: "
      + " and ".join(f"`{t}` {coef[_ix[t]]:+.2f} at rank {_rank[t]:,}"
                     for t in ["call us", "contact us"] if t in _ix) + ".")
    w("`reply stop` is the case in point: the phrase sums to "
      f"{sum(coef[_ix[t]] for t in ['reply', 'stop', 'reply stop'] if t in _ix):+.2f} "
      "across its three")
    w(f"tokens, of which only {coef[_ix['reply stop']]:+.2f} is the bigram that identifies it. A")
    w("compliant sender is charged almost entirely for the ordinary words the")
    w("instruction is made of, not for the instruction.\n")
    w("`dhl` is in the table above for the same reason, with a positive")
    w("coefficient: a real courier notification is penalised partly for")
    w("naming the courier.\n")

    # --- 2b. the side the positive table cannot show -----------------------
    w("### What acquits the 678, and is missing from the 22\n")
    w(f"The table above is sorted by what pushes the {nf} false positives up, so it")
    w("cannot show the larger half of the gap. Of the "
      f"{of_-oh:.2f} that separates the two")
    w(f"rows on \"everything else\", most is negative evidence the {nh} correct")
    w("messages carry and the Australian ones do not. Sorting the other way:\n")
    w(f"| token | coef | mean contribution, the {nh} correct | in n of {nh} | "
      f"in n of the {nf} FPs |")
    w("|---|---:|---:|---:|---:|")
    _negs = sorted(ch.items(), key=lambda kv: kv[1])[:18]
    for feat, tot in _negs:
        jj = _ix[feat]
        w(f"| `{shown(feat)}` | {coef[jj]:+.2f} | {tot/nh:+.4f} | {sh[feat]} | "
          f"{sf.get(feat, 0)} |")
    w("")
    w("The brand tokens are shown as category labels. They are the senders the")
    w("benign class is made of, and that class is the corpus owner's received")
    w("SMS, so naming them would name that person's telco and bank; the mapping")
    w("is gitignored")
    w("with the corpus. Every coefficient and count is the real one.\n")
    _zero = [f for f, _ in _negs if sf.get(f, 0) == 0]
    INDIAN_NEG = [f for f in _zero
                  if f in LABELS or f in {"otp", "bit ly", "bit", "ly",
                                          "https bit", "bank"}]
    w(f"{len(_zero)} of those {len(_negs)} appear in **none** of the {nf} false positives: "
      + ", ".join(f"`{shown(f)}`" for f in _zero) + ".")
    _short = [f for f in _zero if f in {"bit ly", "bit", "ly", "https bit"}]
    _telco = sorted(l for f, l in LABELS.items() if f in _zero and "telco" in l)
    _bankl = sorted({l.split(",")[0] for f, l in LABELS.items()
                     if f in _zero and "bank" in l})
    w("And they are not generic benign words. "
      f"{', '.join('`'+t+'`' for t in _telco)} are")
    w(f"Indian mobile networks; {', '.join('`'+b+'`' for b in _bankl)} is an Indian bank; "
      "`otp` is the")
    w("one-time-password vocabulary of Indian transactional SMS; and "
      f"{len(_short)} of")
    w(f"the {len(_zero)} ({', '.join('`'+f+'`' for f in _short)}) are one URL")
    w("shortener, the one Indian senders route through. That last is worth")
    w("sitting with: **a link shortener is a")
    w("benign feature in this model**, worth "
      f"{coef[_ix['bit ly']]:+.2f} on the bigram alone, because the")
    w("legitimate senders it learned from use it. Those are the benign class's")
    w("credentials for a real institution, and an Australian one presents")
    w("none of them.\n")

    # --- 2c. paired strip test: rank the causes on the same 22 -------------
    w("### Which edit actually clears them\n")
    w("Everything above is attribution. This is intervention: the same "
      f"{nf} messages,")
    w("one edit at a time, rescored by the same arm C. Paired, so each row is")
    w("the same items as every other row.\n")
    OPTOUT_RX = re.compile(
        r"\b(?:reply\s+stop|stop\s+to\s+\w+|text\s+stop|unsubscribe|opt[- ]?out"
        r"|stop|reply|call\s+us|contact\s+us|contact|call|text)\b", re.I)
    URLSTRIP_RX = re.compile(
        r"(?:https?://\S+|www\.\S+|\b[a-z0-9-]{2,}\.(?:com|au|org|net|co)\b\S*)", re.I)
    IND_TOK = IND_PROBE
    AUS_TOK = "ANZ CommBank Telstra Optus myGov Medicare AusPost"
    NOUN_TOK = "table garden window pencil carpet basket ladder"
    _p0 = C.predict_proba(fps)[:, 1]

    def _arm(label, texts):
        pp = C.predict_proba(texts)[:, 1]
        return (f"| {label} | {pp.mean():.3f} | {pp.mean()-_p0.mean():+.3f} | "
                f"{int((pp < THR).sum())}/{nf} |")

    w("| edit | mean p(scam) | change | cleared |")
    w("|---|---:|---:|---:|")
    w(_arm("none (baseline)", fps))
    w(_arm("strip the opt-out and contact vocabulary",
           [OPTOUT_RX.sub(" ", t) for t in fps]))
    w(_arm("strip the URL", [URLSTRIP_RX.sub(" ", t) for t in fps]))
    w(_arm("strip both", [URLSTRIP_RX.sub(" ", OPTOUT_RX.sub(" ", t)) for t in fps]))
    w(_arm(f"**add 7 Indian-register tokens, remove nothing**",
           [t + " " + IND_TOK for t in fps]))
    w("")
    w("The last row is the finding. Removing the compliance vocabulary clears")
    w("a minority; removing the link clears more; but **adding seven Indian")
    w("tokens to an otherwise untouched Australian message clears every one of")
    w(f"the {nf}**. The message still names an Australian bank, still carries its")
    w("link, still says Reply STOP. It is simply no longer judged on that")
    w("alone.\n")
    w("Appending tokens lengthens a message, and L2 normalisation dilutes")
    w("whatever was there, so the append arm needs a length-matched control.")
    w("Seven tokens in every arm:\n")
    w("| 7 appended tokens | summed coef | mean p(scam) | change | cleared |")
    w("|---|---:|---:|---:|---:|")
    for lbl, toks in [("Indian register", IND_TOK),
                      ("**Australian institutions**", AUS_TOK),
                      ("random English nouns", NOUN_TOK)]:
        pp = C.predict_proba([t + " " + toks for t in fps])[:, 1]
        sc = sum(coef[_ix[tk.lower()]] for tk in toks.split() if tk.lower() in _ix)
        w(f"| {lbl} | {sc:+.2f} | {pp.mean():.3f} | {pp.mean()-_p0.mean():+.3f} | "
          f"{int((pp < THR).sum())}/{nf} |")
    w("")
    w("Dilution accounts for the random-noun row and no more. The comparison")
    w("that matters is the middle one against the first: naming seven")
    w("Australian institutions is worth almost nothing to this model, while")
    w("naming seven Indian ones is worth enough to acquit every message in")
    w("the set. The model has learned which institutions are real, and they")
    w("are not Australian ones.\n")

    # ---- 3. the Spam Act hypothesis, refuted -------------------------------
    w("## 3. The compliance-boilerplate hypothesis, and why it fails\n")
    w("Australia's Spam Act 2003 requires commercial electronic messages to")
    w("carry a functional unsubscribe facility. A phisher has no reason to")
    w("provide a working opt-out. That suggests the boilerplate should be a")
    w("*benign* signal and the model has the sign backwards. Measured, it does")
    w("not hold:\n")
    w("| corpus | n | opt-out vocabulary | an actual opt-out instruction |")
    w("|---|---:|---:|---:|")

    def brow(name, texts):
        n = len(texts)
        lo = sum(1 for t in texts if LOOSE.search(t))
        ti = sum(1 for t in texts if TIGHT.search(t))
        w(f"| {name} | {n:,} | {lo/n:.1%} | {ti/n:.1%} |")

    for src in sorted(corpus["source"].unique()):
        g = corpus[(corpus["source"] == src) & (corpus["label"] == POS)]
        if len(g):
            brow(f"{src} **malicious**", g["text"].tolist())
    brow("NC State campaigns **malicious**", ncsu["text"].tolist())
    for src in sorted(corpus["source"].unique()):
        g = corpus[(corpus["source"] == src) & (corpus["label"] != POS)]
        if len(g):
            brow(f"{src} ham", g["text"].tolist())
    brow("private benign, non-Australian", rest["text"].tolist())
    w("")
    uci_m = corpus[(corpus["source"] == "uci") & (corpus["label"] == POS)]["text"].tolist()
    uci_h = corpus[(corpus["source"] == "uci") & (corpus["label"] != POS)]["text"].tolist()
    w(f"**Phishers fake the opt-out, extensively.** "
      f"{sum(1 for t in uci_m if TIGHT.search(t))/len(uci_m):.1%} of UCI malicious carries")
    w(f"a genuine-looking unsubscribe instruction against "
      f"{sum(1 for t in uci_h if TIGHT.search(t))/len(uci_h):.1%} of UCI ham. The")
    w("positive weight is not a dated artifact; it is correct for the")
    w("distribution the model was trained on. The reasoning was right about the")
    w("law and wrong about the attackers.\n")
    aul = sum(1 for t in au_txt if LOOSE.search(t)) / len(au_txt)
    aucamp = rx.au_eval_set()
    acl = sum(1 for t in aucamp["text"] if LOOSE.search(t)) / len(aucamp)
    w("One twist is worth recording, and **not** acting on:\n")
    w("| inside the Australian context | n | opt-out vocabulary |")
    w("|---|---:|---:|")
    w(f"| the {len(aucamp)}-campaign Australian attack set | {len(aucamp)} | {acl:.1%} |")
    w(f"| the Australian {len(au)} benign | {len(au)} | {aul:.1%} |")
    w("")
    w("Inside Australia the sign reverses completely. Both of those are **held-out")
    w("test sets**, so selecting a feature because it separates them is the")
    w("circularity this project has guarded against everywhere else - the same")
    w("rule that forbids adding a brand to `BRANDS` on the strength of watching")
    w("it fail a test. With zero positives in the attack set the effect could not")
    w("be priced honestly in any case. It is recorded as a description of the")
    w("attack population, not used.\n")

    # ---- 4. the actual cause ----------------------------------------------
    w("## 4. The benign training data is from the wrong country\n")
    nonau = priv[~priv["au"]]
    trai = nonau["sender"].str.match(TRAI).fillna(False)
    trai_tr = p_tr["sender"].str.match(TRAI).fillna(False)
    w(f"The `au` flag is a hand-curated list of {au['sender'].nunique()} Australian sender IDs. The")
    w(f"other {nonau['sender'].nunique():,} senders in the corpus are not a neutral remainder:\n")
    w("| | messages | from TRAI-format Indian sender IDs |")
    w("|---|---:|---:|")
    w(f"| received benign messages in training (`p_tr`) | {len(p_tr):,} | "
      f"{int(trai_tr.sum()):,} ({trai_tr.mean():.1%}) |")
    w(f"| arm C's **whole benign class** | {int((y == 0).sum()):,} | "
      f"{int(trai_tr.sum()):,} ({trai_tr.sum()/int((y == 0).sum()):.1%}) |")
    w(f"| all non-Australian benign in the corpus | {len(nonau):,} | "
      f"{int(trai.sum()):,} ({trai.mean():.1%}) |")
    w(f"| distinct such senders | - | {nonau[trai]['sender'].nunique():,} |")
    w("")
    w(f"| content marker | in training (`p_tr`, {len(p_tr):,}) | "
      f"all non-AU benign ({len(nonau):,}) | the Australian {len(au)} |")
    w("|---|---:|---:|---:|")
    for name, rx_ in [("UPI / Aadhaar / GST / NEFT / RuPay", INDIA.pattern),
                      ("opt-out vocabulary", LOOSE.pattern),
                      ("an actual opt-out instruction", TIGHT.pattern)]:
        t_ = int(p_tr["text"].str.contains(rx_, case=False, regex=True).sum())
        a_ = int(nonau["text"].str.contains(rx_, case=False, regex=True).sum())
        b_ = int(au["text"].str.contains(rx_, case=False, regex=True).sum())
        w(f"| {name} | {t_:,} ({t_/len(p_tr):.1%}) | {a_:,} ({a_/len(nonau):.1%}) "
          f"| {b_} ({b_/len(au):.1%}) |")
    w("")
    w(f"The TRAI share of the *whole* benign class is "
      f"{trai_tr.sum()/int((y == 0).sum()):.1%}, because the legacy UCI")
    w("and Mendeley ham makes up the rest. That legacy ham is 2000s-era UK")
    w("personal texting, not commercial SMS of any country, so it is no")
    w("counterweight: for the register at issue here - institutional bulk SMS -")
    w(f"the only examples arm C has are the {len(p_tr):,}, and {trai_tr.mean():.1%} of those are Indian.\n")
    w("So the chain is complete, and every link is measured:\n")
    _ind = int(p_tr["text"].str.contains(INDIA.pattern, case=False, regex=True).sum())
    _lo_n = p_tr["text"].str.contains(LOOSE.pattern, case=False, regex=True).mean()
    _lo_a = au["text"].str.contains(LOOSE.pattern, case=False, regex=True).mean()
    w(f"1. The received-SMS half of the benign class is **Indian**: "
      f"{trai_tr.mean():.1%} of the")
    w(f"   {len(p_tr):,} by sender format, with UPI or Aadhaar references in {_ind:,}")
    w(f"   of them and none at all in the Australian {len(au)}.")
    w("2. So the model learned its *acquitting* features from Indian senders:")
    w("   " + ", ".join(f"`{shown(t)}`" for t in INDIAN_NEG) + ".")
    w("   That is the negative evidence in section 2, and an Australian")
    w("   institution satisfies none of it: seven Australian brand names are")
    w("   worth almost nothing where seven Indian ones acquit every message.")
    w("3. Its *condemning* features it learned largely from UK-era UCI and")
    w("   Mendeley spam, which fakes opt-out language constantly - so the")
    w("   ordinary words of commercial SMS carry positive weight, `stop` and")
    w("   `text` inside the top ten features of the whole vocabulary.")
    w("4. Australian commercial SMS sits in the worst place that leaves:")
    w(f"   it carries the opt-out language {_lo_a/max(_lo_n,1e-9):.1f} times as often as the")
    w(f"   training ham ({_lo_a:.1%} against {_lo_n:.1%}) because the Spam Act asks")
    w("   for it, and carries none of the Indian vocabulary that would")
    w("   otherwise excuse it.")
    w("")
    w("The model's idea of a legitimate business message is an Indian one, and")
    w("the operative half of that is what counts as legitimate rather than what")
    w("counts as fraud. No amount of the data already on hand fixes it: the")
    w("training ham holds "
      f"{int((p_tr['text'].str.contains(LOOSE) & p_tr['text'].str.contains(URL)).sum())} "
      "examples of opt-out language beside a link,")
    w("and not one Australian institutional sender outside the held-out set.\n")

    # ---- 5. consequences ---------------------------------------------------
    w("## 5. What this changes\n")
    w("- **The roadmap item was misphrased.** It is not that 58 messages are too")
    w(f"  few to train on. It is that the {len(p_tr):,} received messages that *are* in")
    w("  training describe a different country's SMS conventions, so the")
    w("  Australian register is unrepresented in the benign class rather than")
    w("  under-represented.")
    w("- **And the mechanism is the missing acquittal, not the compliance")
    w("  words.** The first pass through this blamed the Reply-STOP vocabulary,")
    w("  which is a real contributor but a minor one: stripping it clears 6 of")
    w(f"  {nf}, where adding Indian vocabulary and removing nothing clears {nf} of {nf}.")
    w("  The Australian messages are not so much condemned for what they say")
    w("  as left unacquitted for what they cannot say. That matters for the")
    w("  fix: no amount of work on scam vocabulary addresses it, because the")
    w("  gap is in the benign evidence.")
    w("- **It is a new bound on the private corpus**, alongside the known one:")
    w("  the extraction filter keeps only alphanumeric and short-code senders, so")
    w("  the corpus can never measure anything conditioned on long numbers. Now")
    w("  also: its benign class is predominantly Indian, so any precision figure")
    w("  computed on it is a figure about Indian bulk SMS.")
    w("- **`reports/personal_fp_audit.md` stands and this sharpens it.** That")
    w("  audit found the shipped model learned *personal chat versus bulk")
    w("  commercial*, and that links were secondary (84.8% against 73.5%). Arm C")
    w("  largely fixed that: held-out benign bulk SMS with links now flags at")
    w(f"  {held_linked:.1%}. What it did not fix is the register, because the data it")
    w("  learned the benign class from is Indian.")
    w("- **What would actually help** is legitimate Australian institutional SMS")
    w("  in *training*, from a source that is not one of the two held-out test")
    w("  sets. Nothing in this repository is such a source. That makes the item")
    w("  slow rather than blocked, and the distinction matters, because an")
    w("  earlier draft of this report called it blocked on the grounds that")
    w("  `chat.db` was deleted and the corpus could not be regenerated. That")
    w("  was wrong. What was deleted was the working copy; the live Messages")
    w("  database is intact and still accumulating, and")
    w("  `scripts/extract_personal_sms.py` can be re-run against a fresh copy.")
    w("  Three routes exist, and they are not equivalent:")
    w("")
    w("  1. **Re-extract.** Cheapest, and it deepens the register without")
    w(f"     broadening it: the same {au['sender'].nunique()} Australian sender IDs, more messages")
    w("     each. The frozen 58 must stay out of training, so anything new from")
    w("     those senders needs the paraphrase-family split the pipeline")
    w("     already applies, or it leaks.")
    w("  2. **Recruit donors.** More Australian senders, which is what the")
    w("     measurement above actually says is missing - the gap is register")
    w("     coverage, not message count. Costs a privacy protocol and other")
    w("     people's consent.")
    w("  3. **Supply the acquittal structurally instead of lexically.** If the")
    w("     model cannot acquit an Australian institution on vocabulary, verify")
    w("     its domain instead. That is what arm E already does, and it is")
    w("     measured: Australian false positives 48.3% -> 34.5% -> 22.4% at no")
    w("     cost to recall. None of it is on the phone yet.")
    w("- **Unchanged:** none of the Australian sets were used to select anything")
    w("  here. The frozen manifest behind `reports/au_eval.md` is untouched, and")
    w("  no brand, feature or threshold was picked from a test set.\n")

    OUT.write_text("\n".join(L) + "\n")
    print(f"  arm C false positives on the Australian {len(au)}: {fpC.sum()}/{len(au)} = {fpC.mean():.1%}")
    print(f"  held-out benign WITH links: {held_linked:.1%}")
    print(f"  TRAI-format share, training {trai_tr.mean():.1%} / all non-AU {trai.mean():.1%}")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
