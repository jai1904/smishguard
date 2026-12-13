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
from smishguard.model import StructuralOverride, build, build_with_url_features  # noqa: E402
from smishguard.near_dup import semantic_groups  # noqa: E402
from smishguard.split import add_semantic_groups, grouped_split  # noqa: E402
from smishguard.urlfeat import AU_BRANDS, BRANDS, FEATURES as URL_FEATURES, features as url_features, hosts  # noqa: E402
from smishguard.urlfeat import _extractor  # noqa: E402
from smishguard.sender import brands_claimed  # noqa: E402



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


def ncsu_english_members() -> pd.DataFrame:
    """Every English NC State message with its canonical campaign id.

    `load_ncsu` keeps one row per campaign; the evaluation manifest needs all
    members so that a later `BRANDS` edit cannot silently change test
    membership without the hashes disagreeing.
    """
    raw = pd.read_csv(NCSU, dtype=str, keep_default_na=False, header=0, names=NCSU_COLS)
    u = raw["message"].drop_duplicates()
    u = u[u.str.strip().str.len() > 0]
    eng = u[u.str.contains(EN)
            & ~u.str.contains(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
            & ~u.str.contains(r"[\u0400-\u04ff]")].reset_index(drop=True)
    groups = json.loads(CACHE.read_text())
    if len(groups) != len(eng):
        raise RuntimeError(f"campaign cache {len(groups)} != english subset {len(eng)}")
    return pd.DataFrame({"text": eng, "campaign": groups})


def au_eval_set() -> pd.DataFrame:
    """The frozen Australian evaluation set: one row per AU-targeted campaign.

    The representative is the first member that actually NAMES an Australian
    institution, not `load_ncsu`'s arbitrary first row. Campaign membership uses
    "any member names one", which is what keeps near-duplicate siblings out of
    training, but that alone would let a campaign be scored on text naming
    nothing Australian. Single definition, shared with `build_au_eval.py`, so the
    repo cannot grow two different AU recall figures.
    """
    m = ncsu_english_members()
    named = [bool(AU_BRANDS & set(brands_claimed(t))) for t in m["text"]]
    out = (m[named].drop_duplicates(subset="campaign", keep="first")
           .reset_index(drop=True))
    out["label"], out["source"] = "malicious", "ncsu"
    out["has_url"] = out["text"].map(has_url)
    out["norm"] = out["text"].map(normalise)
    return out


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
    # A campaign is Australian-targeted if ANY member names an Australian
    # institution. Flagging per-member and lifting to the campaign matters: in 14
    # of them only some members name the brand, so flagging the representative
    # alone would leave siblings of held-out messages in training.
    named = pd.Series([bool(AU_BRANDS & set(brands_claimed(t))) for t in df["text"]],
                      index=df.index)
    au_camps = set(df.loc[named, "campaign"])
    df = df.drop_duplicates(subset="campaign", keep="first").reset_index(drop=True)
    df["au"] = df["campaign"].isin(au_camps)
    df["label"], df["source"] = "malicious", "ncsu"
    df["has_url"] = df["text"].map(has_url)
    df["norm"] = df["text"].map(normalise)
    df["sem_group"] = df["campaign"]                  # already grouped
    return df


def fit_eval(train, name, tests, mode="text"):
    mk = {"text": build, "url": build_with_url_features,
          "override": StructuralOverride,
          # Arm F: the same 12 features over urlfeat's own wider url pattern,
          # so a scheme-less host parses whatever its TLD.
          "url_any_tld": lambda: build_with_url_features(any_tld=True)}[mode]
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
            "rec_au_phish": flag(tests["au_phish"]),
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
    # The Australian-targeted campaigns become a held-out test set of their own.
    # Removed AFTER the split, so the non-AU holdout is the same set of campaigns
    # as before minus its AU members, and deltas stay interpretable.
    au_phish = au_eval_set()
    n_tr = n_tr[~n_tr["au"]].reset_index(drop=True)
    n_te = n_te[~n_te["au"]].reset_index(drop=True)
    assert set(au_phish["campaign"]) == set(ncsu.loc[ncsu["au"], "campaign"]), \
        "eval-set campaigns must be exactly the ones excluded from training"

    tests = {"corpus": c_te, "private": p_te, "au": au, "ncsu": n_te,
             "au_phish": au_phish}
    all3 = pd.concat([c_tr, p_tr, n_tr], ignore_index=True)
    arms = [
        ("A. corpus only (shipped)", c_tr, "text"),
        ("B. + real benign SMS", pd.concat([c_tr, p_tr], ignore_index=True), "text"),
        ("C. + benign + modern malicious", all3, "text"),
        ("D. C + structural URL features", all3, "url"),
        ("E. D + verified-brand override", all3, "override"),
        ("F. D, but urlfeat parses any TLD", all3, "url_any_tld"),
    ]
    res = [fit_eval(tr, nm, tests, md) for nm, tr, md in arms]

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
    w(f"| **AU phishing** | **{len(au_phish)}** | **recall on Australian-targeted campaigns, "
      f"never in training** |")
    w("| AU probe | 10 | synthetic 2026 Australian scams and hard negatives |")
    w("")
    w("## Results\n")
    w("| arm | train n | corpus F1 | FP real ham | FP AU 58 | recall modern | "
      "recall AU | AU probe |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in res:
        w(f"| {m['name']} | {m['n']:,} | {m['f1']:.3f} | {m['fp_private']:.1%} | "
          f"{m['fp_au']:.1%} | {m['rec_ncsu']:.1%} | {m['rec_au_phish']:.1%} | "
          f"{m['probe']}/10 |")
    w("")
    w("`FP` columns are the share wrongly flagged, lower is better. `recall")
    w("modern` is the share of held-out real phishing campaigns caught, higher")
    w("is better. `recall AU` is the same on the Australian-targeted campaigns,")
    w("which no arm trains on - see `reports/au_eval.md`.\n")
    w("The Australian campaigns are excluded from every training set here, so")
    w("arms C, D and E differ from an earlier run of this script that had them")
    w("in. That cost about 6% of the NC State training campaigns.\n")
    w("## AU probe, arm by arm\n")
    w("| probe | truth | A | B | C | D | E |")
    w("|---|---|---:|---:|---:|---:|---:|")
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
    _c = next(r for r in res if r["name"].startswith("C."))
    w(f"Arm C flags {_c['fp_private']:.1%} of held-out real benign SMS but "
      f"**{_c['fp_au']:.1%}** of the")
    w("hand-verified Australian messages. The two sets differ in two ways that")
    w("both matter.\n")
    w("| | arm A | arm B | arm C | arm D | arm E | arm F |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for k in sorted(set(kind)):
        m_ = kind == k
        cells = " | ".join(f"{float((r['au_p'][m_.values] >= THR).mean()):.0%}" for r in res)
        w(f"| {k} ({int(m_.sum())}) | " + cells + " |")
    w("")
    _otp = kind == "one-time code / verification"
    _oth = ~_otp
    _rate = lambda r, m_: float((r["au_p"][m_.values] >= THR).mean())  # noqa: E731
    _a, _c2 = res[0], next(r for r in res if r["name"].startswith("C."))
    w("The split is not where it was expected. Arm C largely **fixed**")
    w(f"verification messages ({_rate(_a, _otp):.0%} -> {_rate(_c2, _otp):.0%}): one-time codes have a")
    w("narrow, distinctive vocabulary, and the private training ham contains")
    w("thousands of them, so the pattern generalised. What it did not fix is")
    w(f"everything else, which barely moved ({_rate(_a, _oth):.0%} -> {_rate(_c2, _oth):.0%}).\n")
    w(f"The {int((_c2['au_p'] >= THR).sum())} messages still flagged are courier notifications, account and")
    w("payment notices, onboarding and card alerts - a few international-courier")
    w("delivery texts, rideshare onboarding, telco payment and account alerts, a")
    w("bank card security alert. (Senders are described rather than named, and")
    w("counts per category are left out, because the per-sender list is kept out")
    w("of this repo.) Those")
    w("are exactly the flows NC State's phishing impersonates. A genuine courier")
    w("delivery notice and a fake one share almost every word; the difference is")
    w("the sender and the domain, which a bag of words cannot see. Teaching the")
    w("model that impersonation text is malicious drags the real article across")
    w("with it.\n")
    w("Distribution compounds it. The Australian 58 is the only benign test set")
    w("with no representation in training - the private training ham is")
    w("dominated by Indian transactional SMS, and an Indian e-commerce dispatch")
    w(f"notice does not read like an international courier's. The {_c['fp_private']:.1%} figure is")
    w("in-distribution")
    w(f"and flattering; **{_c['fp_au']:.1%} is the out-of-distribution number**, and it is the")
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
    w(f"**{_c['fp_au']:.1%} -> {d['fp_au']:.1%}** with recall holding at {d['rec_ncsu']:.1%}.\n")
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
    w("## Arm E: letting verified structure overrule the text\n")
    e = res[4]
    w("`StructuralOverride` forces the verdict to ham when")
    w("`brand_verified_strict` holds, instead of letting one binary feature")
    w("vote against 23,000 text dimensions.\n")
    w("Strict verification is not the same as `brand_verified`. It requires")
    w("that **every** URL in the message resolve to a domain of a brand the")
    w("message names (plus a short neutral list for app stores), and that")
    w("nothing structurally suspicious appears anywhere. The loose version is")
    w("unsafe to act on: an attacker pastes one genuine link beside the")
    w("malicious one and the filter switches itself off. The override is also")
    w("one-directional - it can only clear a message, never condemn one, so a")
    w("bug costs recall and never manufactures a false accusation.\n")
    strict_ncsu = sum(1 for t in n_te["text"] if url_features(t)["brand_verified_strict"])
    w("Measured before wiring it in:\n")
    w(f"- clears **{int(sum(url_features(t)['brand_verified_strict'] for t in au['text']))} of {len(au)}** legitimate Australian messages")
    w(f"- wrongly clears **{strict_ncsu} of {len(n_te):,}** held-out phishing campaigns\n")
    w(f"Result: Australian false positives **{res[3]['fp_au']:.1%} -> {e['fp_au']:.1%}**, recall")
    w(f"unchanged at {e['rec_ncsu']:.1%}, corpus F1 {e['f1']:.3f}.\n")
    bad_e = [t for t, q in zip(au["text"], e["au_p"]) if q >= THR]
    e_nourl = sum(1 for t in bad_e if not hosts(t))
    e_ver = sum(1 for t in bad_e if url_features(t)["brand_verified"])
    w(f"What remains is {len(bad_e)} messages, and the composition has changed")
    w("completely:\n")
    w("| | n |")
    w("|---|---:|")
    w(f"| no URL at all | {e_nourl} |")
    w(f"| URL present, brand not in the allowlist | {len(bad_e)-e_nourl-e_ver} |")
    w(f"| brand verified yet still flagged | {e_ver} |")
    w("")
    w("The last row was 10 before the override and is now the measure of")
    w("whether the architecture change did what it claimed. The remainder is")
    w("no longer a modelling failure: it is messages with no link to reason")
    w("about, and brands missing from a hand-written allowlist.\n")
    w("### Why widening the allowlist did not help\n")
    all_domains = {d for v in BRANDS.values() for d in v}
    ex = _extractor()

    def owned(t):
        for h in hosts(t):
            r = ex(h)
            if f"{r.domain}.{r.suffix}" in all_domains:
                return True
        return False

    no_url = [t for t in bad_e if not hosts(t)]
    third = [t for t in bad_e if hosts(t) and not owned(t)]
    w(f"The allowlist was expanded from 28 to **{len(BRANDS)} brands / "
      f"{len(all_domains)} domains**, enumerated by sector for the Australian")
    w("market - banks, telcos, government, couriers, health insurers, utilities,")
    w("retail - deliberately *not* by reading which test messages failed, which")
    w("would have been fitting to the held-out set.\n")
    w(f"It changed the Australian figure by nothing. Of the {len(bad_e)} messages still")
    w("flagged:\n")
    w("| | n |")
    w("|---|---:|")
    w(f"| no URL at all | {len(no_url)} |")
    w(f"| URL on third-party infrastructure | {len(third)} |")
    w(f"| URL on an allowlisted brand domain | {len(bad_e)-len(no_url)-len(third)} |")
    w("")
    w("The middle row is the real limit, and only one of those is a missing")
    w("brand. The rest are legitimate Australian senders whose links point at a")
    w("marketing shortener, a real-estate application portal, or a recruiting")
    w("SaaS tenant - never at their own domain. Brand-domain verification is")
    w("structurally unable to help there, because the brand's domain never")
    w("appears. A shortener used by a supplement retailer and a shortener used")
    w("by a phishing campaign are the same object.\n")
    w("So the ceiling on this approach is not allowlist size. It is that a")
    w("large share of legitimate bulk SMS is sent on infrastructure")
    w("indistinguishable from the attacker's. Raising it needs a signal the")
    w("message body does not carry - the sender ID, which iOS does hand the")
    w("extension, and which this project has not used because the corpora do")
    w("not have it.\n")
    w("## Two parsing bugs worth recording\n")
    w("The first version of the override cleared a real phishing message:\n")
    w("```")
    w("  ANZ: $65.37 sent to [name] - 03/08. If this was NOT done by you,")
    w("  visit: anz.com.au.verify42.ga/")
    w("```")
    w("**1. Host truncation.** The registered domain is `verify42.ga`; the")
    w("brand is a subdomain prefix.")
    w("`URL_RE` stops at the first recognised bare TLD, so the host read as")
    w("`anz.com.au` and verification passed. `urlfeat.hosts` now re-reads the")
    w("host from the source text and trims trailing labels until the public")
    w("suffix list recognises one, which handles both this attack and a")
    w("sentence running straight on from a link. Wrongly cleared phishing went")
    w("from 1 to 0, and arm D improved on its own because the features were")
    w("reading the wrong domain throughout.\n")
    w("That 1 to 0 counts only the campaigns in this corpus, and it is not a")
    w("claim that the override cannot be bypassed. `reports/adversarial.md`")
    w("section 4 constructs a message strict verification clears: brand named,")
    w("a genuine first-party URL, and the call-to-action in a phone number the")
    w("features never read. No corpus campaign has that shape, so the search")
    w("that produced 1 to 0 could not have found it.\n")
    w("**2. Substring brand matching.** Brands were matched with `brand in")
    w("text`. Harmless with the original 28 entries; the moment the allowlist")
    w("gained ING, `ing` matched *including*, *inspecting*, *signing* and")
    w("*Everything*, firing `brand_mismatch` on most English sentences and")
    w("suppressing verification on legitimate messages. It also inflated the")
    w("apparent detection signal: `brand_mismatch` looked like it fired on")
    w("75.8% of real phishing, against 9.0% once matching was corrected to word")
    w("boundaries. A short entry in an allowlist is a trap.\n")
    w("## Where this leaves it\n")
    w("Four arms, and none shippable in Australia:\n")
    w("- **A** catches modern phishing but junks 81% of real Australian messages")
    w("- **B** stops the false alarms and catches almost nothing")
    w(f"- **C** does both well except on the Australian set, at {_c['fp_au']:.1%}")
    w(f"- **D** structural features bring that to {d['fp_au']:.1%}")
    w(f"- **E** the override brings it to **{e['fp_au']:.1%}**, at no cost to recall\n")
    w("Arm E is the best configuration measured and still junks roughly one in")
    w("four legitimate Australian messages. The architecture hypothesis was")
    w("right and is now spent: what is left needs the allowlist to cover more")
    w("senders, and needs Australian benign data in *training*. 58 hand-checked")
    w("messages is enough to measure a failure, not to fix one.\n")
    OUT.write_text("\n".join(L) + "\n")

    for m in res:
        print(f"  {m['name']:32} n={m['n']:>6,} F1={m['f1']:.3f} "
              f"FPreal={m['fp_private']:6.1%} FPau={m['fp_au']:6.1%} "
              f"recNCSU={m['rec_ncsu']:6.1%} probe={m['probe']}/10")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
