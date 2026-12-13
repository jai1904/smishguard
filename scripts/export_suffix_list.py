"""Export the public suffix list and brand table into the Swift package.

`src/smishguard/urlfeat.py` reads registered domains with `tldextract`, pinned
to its bundled snapshot (`suffix_list_urls=()`) so it never touches the
network. The Swift port has to answer identically, which means shipping the
same rules and matching the same algorithm.

Writes three things:

  ios/.../PublicSuffixData.swift   the ICANN rules, generated, committed
  ios/.../BrandData.swift          BRANDS / SHORTENERS / NEUTRAL_DOMAINS
  artifacts/parity_hosts.json      host -> (subdomain, domain, suffix), gitignored

Why generated Swift source rather than a bundled .dat resource: the Message
Filter extension links SmishGuardCore but loads data files from `Bundle.main`,
so a resource has to be added to the extension target by hand. If someone
forgets, `Bundle.main.url(forResource:)` returns nil at runtime and brand
verification silently stops working - an override that silently stops clearing
messages is exactly the failure that is hardest to notice. Compiled-in rules
cannot go missing, and `swift test` needs no setup.

Two sections of the list exist and only one counts. tldextract defaults to
`include_psl_private_domains=False`, so `foo.blogspot.com` has suffix `com`,
not `blogspot.com`. Exporting the private section too would change the answer
on shorteners and app-store hosts, so this takes the ICANN section only and
asserts the resulting count.

Usage: python -I scripts/export_suffix_list.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SWIFT_DIR = ROOT / "ios/SmishGuardCore/Sources/SmishGuardCore"
ARTIFACTS = ROOT / "artifacts"
PRIVATE_MARKER = "// ===BEGIN PRIVATE DOMAINS==="

# The Mozilla notice travels with the data. The list is MPL-2.0; this project
# redistributes it compiled into a Swift file, which is still redistribution.
MPL_NOTICE = """// Public suffix rules from the Mozilla Public Suffix List.
//
//   This Source Code Form is subject to the terms of the Mozilla Public
//   License, v. 2.0. If a copy of the MPL was not distributed with this
//   file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Source: https://publicsuffix.org/list/public_suffix_list.dat, via the
// snapshot bundled with the `tldextract` Python package, so that this file
// and `src/smishguard/urlfeat.py` answer from identical rules.
//
// ICANN section only. tldextract defaults to include_psl_private_domains=False,
// so the private section is deliberately absent: with it, foo.blogspot.com
// would have suffix `blogspot.com` instead of `com` and the two ports would
// disagree."""

# Hosts whose extraction must be identical in both languages. Edge cases first,
# then every domain the brand table trusts, then shapes seen in the corpora.
EDGE_HOSTS = [
    # unknown TLD -> empty suffix, which `_trim_to_valid_suffix` depends on
    "localhost", "example", "foo.invalidtld",
    # a suffix with nothing in front of it
    "com", "com.au", "au", "gov.au",
    # wildcard rules
    "ck", "a.b.c.ck", "nom.br", "a.nom.br", "b.a.nom.br",
    # exception rules
    "www.ck", "city.kawasaki.jp", "foo.city.kawasaki.jp",
    # punycode
    "xn--80ao21a", "xn--p1ai", "foo.xn--p1ai", "xn--kput3i", "xn--rht27z.jp",
    # depth and case and trailing dots
    "a.b.c.d.e.f.com", "FOO.COM", "trailing.com.", "dots..com", "a..b.com",
    # the host shape that made urlfeat stop trusting URL_RE's span
    # `anz.com.au.verify42.ga` is a synthetic stand-in: same shape as a real
    # held-out Australian campaign (brand's genuine domain as a subdomain
    # prefix, real registrant on a TLD `_BARE_TLDS` does not list), invented
    # hostname. Held-out text must not appear in a fixture or a test.
    "anz.com.au.verify42.ga", "commbank-secure.id-check.com",
    "my.gov.au", "service.nsw.gov.au", "apps.apple.com",
    # shorteners
    "bit.ly", "t.co", "lnkd.in", "amzn.to", "goo.gle",
]


def main() -> int:
    try:
        import tldextract
    except ImportError:
        print("tldextract not installed; run pip install -r requirements.txt")
        return 1

    snapshot = pathlib.Path(tldextract.__file__).parent / ".tld_set_snapshot"
    if not snapshot.exists():
        print(f"no snapshot at {snapshot}")
        return 1
    text = snapshot.read_text(encoding="utf-8")
    if PRIVATE_MARKER not in text:
        print("snapshot has no private-domain marker; refusing to guess")
        return 1

    # Take the set tldextract itself resolves against, not a re-parse of the
    # file. They agree on count, but not on form: the list states
    # internationalised rules in Unicode (`рф`), while a host extracted by
    # `urlfeat.HOSTCHARS` is ASCII-only and so can only ever carry the
    # punycode form (`xn--p1ai`). Python copes because tldextract IDNA-decodes
    # the host before matching; Swift would need an IDNA implementation to do
    # the same. Emitting both forms avoids that, and the punycode form is the
    # one that matters here - `reports/adversarial.md` records that punycode
    # IDN homographs are registrable and do resolve.
    ex_warm = tldextract.TLDExtract(suffix_list_urls=())
    ex_warm("warmup.com")
    base = sorted(ex_warm._extractor.tlds_excl_private)
    if not (6000 < len(base) < 9000):
        print(f"unexpected rule count {len(base)}; check the snapshot")
        return 1

    def punycode(rule: str) -> str:
        prefix, body = "", rule
        if body.startswith("*."):
            prefix, body = "*.", body[2:]
        elif body.startswith("!"):
            prefix, body = "!", body[1:]
        labels = [lab.encode("idna").decode("ascii")
                  if any(ord(c) > 127 for c in lab) else lab
                  for lab in body.split(".")]
        return prefix + ".".join(labels)

    rules, added = list(base), 0
    for r in base:
        if any(ord(c) > 127 for c in r):
            enc = punycode(r)
            if enc != r:
                rules.append(enc)
                added += 1
    rules = sorted(set(rules))
    print(f"ICANN set {len(base):,} + {added} punycode forms = {len(rules):,} rules")

    # Sanity: the snapshot must still be the ICANN/private split we assume.
    icann_lines = [ln.strip() for ln in text.split(PRIVATE_MARKER)[0].splitlines()
                   if ln.strip() and not ln.startswith("//")]
    if len(icann_lines) != len(base):
        print(f"ICANN section has {len(icann_lines)} lines but tldextract "
              f"resolves {len(base)}; the private split moved")
        return 1

    wildcards = [r for r in rules if r.startswith("*.")]
    exceptions = [r for r in rules if r.startswith("!")]
    print(f"wildcard {len(wildcards)}  exception {len(exceptions)}")

    # ---- PublicSuffixData.swift ----
    body = "\n".join(rules)
    assert '"""' not in body and "\\" not in body, "rule text would break the literal"
    swift = f'''{MPL_NOTICE}
//
// GENERATED by scripts/export_suffix_list.py - do not edit by hand.
// {len(rules)} rules: {len(wildcards)} wildcard, {len(exceptions)} exception.

enum PublicSuffixData {{
    /// One rule per line, exactly as the list states them.
    static let rules = """
{body}
"""
}}
'''
    (SWIFT_DIR / "PublicSuffixData.swift").write_text(swift, encoding="utf-8")
    print(f"PublicSuffixData.swift  {len(swift):,} bytes")

    # ---- BrandData.swift ----
    from smishguard.urlfeat import BRANDS, NEUTRAL_DOMAINS, SHORTENERS

    def swift_set(items) -> str:
        return ", ".join(f'"{i}"' for i in sorted(items))

    brand_entries = ",\n".join(
        f'        "{b}": [{swift_set(d)}]' for b, d in sorted(BRANDS.items()))
    brands_swift = f'''// GENERATED by scripts/export_suffix_list.py - do not edit by hand.
//
// Mirrors `BRANDS`, `SHORTENERS` and `NEUTRAL_DOMAINS` in
// src/smishguard/urlfeat.py. Generated rather than retyped because the two
// copies deciding different things is the `au_eval_set` failure again: a
// brand present on one side only would make the Swift override clear a
// message the Python evaluation says it flags, and the parity suite would
// still pass on text alone.
//
// {len(BRANDS)} brands, {len({d for v in BRANDS.values() for d in v})} unique domains
// ({sum(len(v) for v in BRANDS.values())} brand-domain pairs; some domains serve several
// brand spellings, e.g. commbank.com.au for commbank/commonwealth bank/netbank).

enum BrandData {{
    static let brands: [String: Set<String>] = [
{brand_entries}
    ]

    static let shorteners: Set<String> = [{swift_set(SHORTENERS)}]

    static let neutralDomains: Set<String> = [{swift_set(NEUTRAL_DOMAINS)}]
}}
'''
    (SWIFT_DIR / "BrandData.swift").write_text(brands_swift, encoding="utf-8")
    print(f"BrandData.swift         {len(BRANDS)} brands, "
          f"{len({d for v in BRANDS.values() for d in v})} unique domains")

    # ---- host-extraction parity fixture ----
    # `urlfeat.hosts` lowercases and strips outer dots before tldextract sees
    # anything, so the fixture records that normalised host. Testing the raw
    # form instead would pin Swift to tldextract's handling of leading dots,
    # which this pipeline never produces.
    hosts = list(dict.fromkeys(
        h.lower().strip(".") for h in (
            EDGE_HOSTS
            + sorted({d for ds in BRANDS.values() for d in ds})
            + sorted(SHORTENERS)
            + sorted(NEUTRAL_DOMAINS))))
    cases = []
    for h in hosts:
        r = ex_warm(h)
        cases.append({"host": h, "subdomain": r.subdomain,
                      "domain": r.domain, "suffix": r.suffix})
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "parity_hosts.json").write_text(
        json.dumps({"cases": cases}, indent=1), encoding="utf-8")
    print(f"parity_hosts.json       {len(cases)} host cases")

    # ---- full feature-vector parity, on real corpus text ----
    #
    # Hand-written cases test what I thought to test. These are every message
    # the public corpora actually contain, which is where the shapes that
    # broke host extraction came from in the first place. Private and NC State
    # text is NOT written here: both are gitignored and not redistributable,
    # and artifacts/ is gitignored but the distinction is worth keeping.
    from smishguard.data import dedup, load_all
    from smishguard.urlfeat import FEATURES, features, hosts

    def rx_ncsu():
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rx", ROOT / "scripts/retrain_experiments.py")
        rx = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rx)
        return rx.load_ncsu()

    # The public corpora are 2012-era UK spam and ham, and the brand table is
    # mostly Australian, so they contain no strictly-verified message at all -
    # 0 of 9,130. The one feature the override acts on would go untested. These
    # probes exercise each path deliberately. They are synthetic inputs with
    # Python as the oracle, invented here rather than drawn from any evaluation
    # set: the Australian 58 and the 184-campaign attack set are held out and
    # nothing may be read off them, including which text makes a feature fire.
    PROBES = [
        # Arm F regressions, each a defect its first version shipped with.
        # Scheme hosts must not be suffix-gated: an IPv4 literal has none.
        "verify at http://203.0.113.5/login",
        "transfer now at https://10.0.0.1:8443/pay",
        # An email local part is a dotted token, and the authority reads
        # through `@`, so this returned the mail domain twice.
        "mail john.smith@gmail.com for details",
        "write to a.b@foo.com or c.d.e@sub.example.co.uk",
        # SCHEME allows dots, so a sentence running into a link parsed
        # "below.https" as the scheme and returned the host twice.
        "the link below.https://trust-w.ingress-x.ewp.live/center/a.html now",
        "verified.This is fine.https://is.gd/r0sw9d end",
        # Dotted tokens the suffix list must refuse.
        "unpaid toll of $4.87 due now",
        "e.g. nothing here, i.e. nothing at all",
        "version 1.2.3 released",
        # The shape arm F exists to parse, which arm D cannot see at all.
        "ATO: pay now at ato-gov.pay-now.co",
        "track your parcel at bit.ly/3xYz9 today",
        "AusPost redelivery auspost-au.secure.io/track",
        # strict verification: brand named, every host registered to it
        "AusPost: your parcel is ready. Track at https://auspost.com.au/track",
        "CommBank: card ending 00 approved. Details at https://commbank.com.au",
        # ... and the decoy that strict verification exists to defeat
        "CommBank alert: verify now at https://commbank-secure.id-check.com "
        + "or read more at https://commbank.com.au",
        # brand as a subdomain prefix someone else registered
        "ANZ: unusual login. Confirm at https://anz.com.au.verify42.ga/login",
        # a neutral domain alongside the brand's own
        "Apple: get the app at https://apps.apple.com/au/app and "
        + "manage at https://apple.com",
        # shortener, which blocks strict verification even with a named brand
        "Medicare: your claim is processed. See https://bit.ly/3xYzAbC",
        # raw IP host
        "Westpac: action required http://192.168.13.7/verify",
        # confusable capital I inside a lowercase word
        "Your AusPost deIivery is held: https://auspost.com.au/redeliver",
        # nonstandard suffix and a hyphenated, digit-bearing domain
        "Linkt toll unpaid: https://linkt-pay93.xyz/au",
        # deep subdomain
        "myGov: https://a.b.c.d.my.gov.au/notice",
        # brand named, no link at all
        "Telstra: your bill is ready. Reply STOP to opt out.",
        # no brand, no link
        "running 10 mins late, see you there",
        # --- shapes that stress URL_RE and the anchored host match, which are
        # the riskiest parts of the hand-translation ---
        "sentence runs straight into auspost.com.au.Track your parcel now",
        "WWW.AUSPOST.COM.AU/TRACK shouting in caps",
        "scheme with port https://commbank.com.au:8443/login",
        "userinfo in the url https://user:pw@anz.com.au/path",
        "two links together https://a.com,https://b.net end",
        "bare domain mid-sentence: visit example.com, then leave",
        "trailing punctuation https://auspost.com.au/track.",
        "parens (https://linkt.com.au/pay) and brackets [telstra.com]",
        "ambiguous two-letter tld not matched: mail id.convey the message",
        "doubled dots host http://dots..com/x",
        "hyphen at a label edge http://-lead.com/ and http://trail-.com/",
        "very deep http://a.b.c.d.e.f.g.h.auspost.com.au/x",
        "punycode host https://xn--p1ai/path and https://foo.xn--p1ai/y",
        "uppercase scheme HTTPS://COMMBANK.COM.AU/x",
        "no tld http://localhost:8080/admin",
        "ip with port http://10.0.0.1:81/a",
        "query and fragment https://my.gov.au/a?b=c#d",
        "unicode text \u0440\u0444 beside https://auspost.com.au/t",
        # --- the two override bypasses fixed on 2026-12-13; every one of
        # these resolves to an attacker domain in a browser ---
        "CommBank: verify now https://commbank.com.au@evil.ru/login",
        "CommBank: verify https://commbank.com.au,https://evil.ru/login",
        "CommBank https://commbank.com.au and https://evil.ru/x",
        "AusPost: track https://user:pw@auspost.com.au.evil.ru/t",
        "ANZ https://anz.com.au:8443@203.0.113.9/x",
    ]
    # ICU and Python do not have to agree on `\b` and `\w`, and BRAND_RE,
    # CONFUSABLE and URL_RE all depend on `\b`. The public corpora are
    # mostly-ASCII 2012 UK text, so they cannot exercise that: the characters
    # at risk - zero-width joiners, combining marks, soft hyphens, Cyrillic
    # lookalikes - only appear in the NC State corpus and in what the
    # adversarial operators produce. Both go in.
    UNICODE_EDGE = [
        "AusPost\u200c deIivery https://auspost.com.au/t",       # ZWNJ
        "AusPost\u200d deIivery https://auspost.com.au/t",       # ZWJ
        "AusPo\u0301st deIivery https://auspost.com.au/t",       # combining acute
        "CommBank\u00ad verify https://commbank.com.au/x",       # soft hyphen
        "\u0410NZ confirm https://anz.com.au/x",                 # Cyrillic A
        "mygov deIivery https://my.gov.au/x\u200b",              # ZWSP
        "\u0410\u0423\u0421 deIivery auspost.com.au/t",          # all-Cyrillic word
    ]

    from smishguard import adversarial as adv
    # The two `_unlisted` operators matter most here: they produce the shape
    # where `hosts()` returns nothing at all, so parity has to hold on the
    # empty case as well as the parsed one.
    OPERATORS = [adv.homoglyph_ascii, adv.homoglyph_script,
                 adv.homoglyph_script_max, adv.pad_whitespace,
                 adv.route_suffix, adv.tld_swap, adv.tld_swap_unlisted,
                 adv.homoglyph_prose_and_tld,
                 adv.homoglyph_prose_and_tld_unlisted]

    corpus = dedup(load_all())
    texts = corpus["text"].astype(str).tolist() + PROBES + UNICODE_EDGE

    # NC State is MIT-licensed and artifacts/ is gitignored, so its text may
    # go in the fixture. One representative per campaign keeps it to a few
    # thousand rows, and every operator is applied to each - that is the
    # population the harness actually perturbs.
    try:
        ncsu = rx_ncsu()
    except Exception as exc:  # pragma: no cover - corpus is gitignored
        print(f"  NC State unavailable ({exc}); fixture covers public corpus only")
        ncsu = None
    if ncsu is not None:
        reps = (ncsu.groupby("campaign")["text"].first().astype(str).tolist())
        texts += reps
        for op in OPERATORS:
            texts += [op(t) for t in reps]
        print(f"  + {len(reps):,} NC State campaign representatives, "
              f"x{len(OPERATORS)} operators")
    # Both arms in one fixture. Arm D (the deployed one) and arm F differ only
    # in which url pattern urlfeat uses, so the Swift port has to be asserted
    # in both modes or a divergence in the one that is not deployed goes
    # unseen until it is.
    rows = [{"text": t,
             "hosts": hosts(t),
             "vector": [features(t)[k] for k in FEATURES],
             "hosts_any_tld": hosts(t, any_tld=True),
             "vector_any_tld": [features(t, any_tld=True)[k] for k in FEATURES]}
            for t in texts]
    (ARTIFACTS / "parity_urlfeat.json").write_text(
        json.dumps({"feature_names": FEATURES, "rows": rows}), encoding="utf-8")
    withurl = sum(1 for r in rows if r["hosts"])
    strict = sum(1 for r in rows if r["vector"][FEATURES.index("brand_verified_strict")])
    print(f"parity_urlfeat.json     {len(rows):,} rows "
          f"({len(PROBES)} probes; {withurl:,} with a host, "
          f"{strict} strictly verified)")
    nonzero = sum(1 for i, k in enumerate(FEATURES)
                  if any(r["vector"][i] for r in rows))
    if nonzero < len(FEATURES):
        dead = [k for i, k in enumerate(FEATURES)
                if not any(r["vector"][i] for r in rows)]
        print(f"  WARNING: never fires, so never tested: {dead}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
