"""Structural URL features, computable entirely offline.

The text model cannot separate a genuine courier notice from an impersonated
one, because they share almost every word (`reports/retrain.md`). What differs
is the link. These features read the link's structure only.

Everything here must hold on a phone with no network, because the Message
Filter extension never calls out. That rules out WHOIS, domain age, DNS and
reputation lookups, and leaves the public suffix list, which ships offline.

The centrepiece is BRAND-DOMAIN MISMATCH: the message names a brand, but no
URL in it is registered to that brand. `commbank-secure.id-check.com` puts the
brand in a subdomain anyone can create; the registered domain is `id-check.com`.
`auspost.com.au` is registered to the brand itself.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .data import URL_RE

# Brand token -> registered domains ("domain.suffix") that legitimately carry it.
BRANDS: dict[str, set[str]] = {
    # Australian banks
    "commbank": {"commbank.com.au", "cba.com.au"},
    "commonwealth bank": {"commbank.com.au", "cba.com.au"},
    "netbank": {"commbank.com.au"},
    "anz": {"anz.com", "anz.com.au"},
    "westpac": {"westpac.com.au"},
    "nab": {"nab.com.au"},
    "st george": {"stgeorge.com.au"},
    "bankwest": {"bankwest.com.au"},
    "bendigo": {"bendigobank.com.au"},
    "suncorp": {"suncorp.com.au"},
    "macquarie": {"macquarie.com.au", "macquarie.com"},
    "ubank": {"ubank.com.au"},
    "ing": {"ing.com.au"},
    # Australian government and services
    "mygov": {"my.gov.au", "servicesaustralia.gov.au", "humanservices.gov.au"},
    "ato": {"ato.gov.au"},
    "medicare": {"servicesaustralia.gov.au"},
    "centrelink": {"servicesaustralia.gov.au"},
    "services australia": {"servicesaustralia.gov.au"},
    "service nsw": {"service.nsw.gov.au", "nsw.gov.au"},
    "vicroads": {"vicroads.vic.gov.au"},
    "asic": {"asic.gov.au"},
    # Tolls
    "linkt": {"linkt.com.au"},
    "e-toll": {"linkt.com.au"},
    "transurban": {"transurban.com"},
    "eastlink": {"eastlink.com.au"},
    # Telcos
    "telstra": {"telstra.com", "telstra.com.au"},
    "optus": {"optus.com.au"},
    "vodafone": {"vodafone.com.au"},
    "tpg": {"tpg.com.au"},
    "belong": {"belong.com.au"},
    # Couriers
    "auspost": {"auspost.com.au"},
    "australia post": {"auspost.com.au"},
    "startrack": {"startrack.com.au"},
    "couriersplease": {"couriersplease.com.au"},
    "aramex": {"aramex.com.au", "aramex.com"},
    "dhl": {"dhl.com", "dhl.de", "dhl.co.uk"},
    "fedex": {"fedex.com"},
    "usps": {"usps.com"},
    "ups": {"ups.com"},
    "tnt": {"tnt.com"},
    # Health insurers
    "medibank": {"medibank.com.au"},
    "bupa": {"bupa.com.au"},
    "hcf": {"hcf.com.au"},
    "nib": {"nib.com.au"},
    # Utilities
    "agl": {"agl.com.au"},
    "origin energy": {"originenergy.com.au"},
    "energyaustralia": {"energyaustralia.com.au"},
    # Retail
    "woolworths": {"woolworths.com.au"},
    "coles": {"coles.com.au"},
    "jb hi-fi": {"jbhifi.com.au"},
    "bunnings": {"bunnings.com.au"},
    "kmart": {"kmart.com.au"},
    # Global consumer
    "paypal": {"paypal.com", "paypal.com.au"},
    "apple": {"apple.com", "icloud.com", "apple.co"},
    "google": {"google.com", "google.com.au", "goo.gle"},
    "microsoft": {"microsoft.com", "live.com"},
    "amazon": {"amazon.com", "amazon.com.au", "amzn.to"},
    "netflix": {"netflix.com"},
    "spotify": {"spotify.com"},
    "ebay": {"ebay.com", "ebay.com.au"},
    "airbnb": {"airbnb.com", "airbnb.com.au"},
    "uber": {"uber.com", "ubereats.com", "t.uber.com"},
    "doordash": {"doordash.com"},
    "linkedin": {"linkedin.com", "lnkd.in"},
    "coinbase": {"coinbase.com"},
    "binance": {"binance.com"},
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "rebrand.ly", "shorturl.at", "t.ly", "tiny.cc",
    "bl.ink", "lnkd.in", "tx.vc", "u.to", "v.gd", "s.id", "qr.ae",
}

# Brand names must match as WORDS. Substring matching looks harmless until
# the allowlist gains a short brand: "ing" then matches "including",
# "inspecting", "signing" and "Everything", firing brand_mismatch on most
# English sentences.
BRAND_RE = {b: re.compile(rf"\b{re.escape(b)}\b", re.I) for b in BRANDS}

IPV4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
# No `^`: this is used with `.match(text, pos)`, which already anchors at
# `pos`, whereas `^` would only ever match at the start of the whole string
# and so would silently never skip the scheme.
SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://", re.I)
# A capital I, capital O or a digit standing inside an otherwise lowercase
# word: deIivery, appIepay, c0inbase. Lowercase `l` is deliberately NOT here -
# it is the legitimate letter, and including it matches "balance".
# 84 messages in the NC State corpus carry this (reports/ncsu_audit.md).
CONFUSABLE = re.compile(r"\b[a-z]{2,}[IO01][a-z]{2,}\b")

FEATURES = [
    "n_urls", "has_shortener", "max_subdomain_depth", "domain_has_hyphen",
    "domain_has_digit", "host_is_ip", "brand_mismatch", "brand_verified",
    "brand_in_subdomain", "nonstandard_tld", "confusable_word",
    "brand_verified_strict",
]

# Registered domains that may legitimately appear alongside a brand's own:
# app stores, opt-out and consent endpoints. Kept deliberately short.
# Which of the above are unambiguously Australian institutions. Used only by the
# reporting and evaluation scripts, never by the model: it decides whether an
# impersonation counts as Australian-targeted. Brands with large Australian arms
# but a global name are excluded, because a text saying "Vodafone", "ING",
# "Kmart" or "TNT" could target any of a dozen countries and so says nothing
# about Australian targeting. Defined here, beside BRANDS, so the three scripts
# that need it cannot drift apart - one of them once counted DoorDash as
# Australian and put US phishing into an Australian evaluation set.
NON_AU_BRANDS = frozenset({
    "airbnb", "amazon", "apple", "aramex", "binance", "coinbase", "dhl",
    "doordash", "ebay", "fedex", "google", "ing", "kmart", "linkedin",
    "microsoft", "netflix", "paypal", "spotify", "tnt", "uber", "ups", "usps",
    "vodafone",
})
AU_BRANDS = frozenset(BRANDS) - NON_AU_BRANDS

NEUTRAL_DOMAINS = {
    "apps.apple.com", "play.google.com", "apple.co", "itunes.apple.com",
}


@lru_cache(maxsize=1)
def _extractor():
    import tldextract
    # suffix_list_urls=() forces the bundled snapshot: no network, ever.
    return tldextract.TLDExtract(suffix_list_urls=())


HOSTCHARS = re.compile(r"[A-Za-z0-9._-]+")


def _trim_to_valid_suffix(host: str) -> str:
    """Drop trailing labels until the public suffix list recognises one.

    Greedy host capture can swallow the next word when a sentence runs
    straight on from a link ("auspost.com.au.Track your parcel"). Trimming
    from the right fixes that, while leaving a genuine deep host intact.
    """
    ex = _extractor()
    parts = host.split(".")
    while len(parts) >= 2:
        h = ".".join(parts)
        if ex(h).suffix:
            return h
        parts.pop()
    return host


# A URL's authority, coarsely: host characters plus the `@` and `:` that
# userinfo and a port introduce. Read wide, then resolve, then narrow back to
# host characters - reading straight with HOSTCHARS stops at `@` and hands
# back credentials as if they were the host.
AUTHORITY_CHARS = re.compile(r"[A-Za-z0-9._\-@:]+")
# A url beginning, used to re-split a greedy match that swallowed a second one.
URL_START = re.compile(r"https?://|www\.", re.I)

# urlfeat's OWN url pattern, used only when `any_tld=True`.
#
# `data.URL_RE` matches a scheme-less host only when its TLD is in
# `_BARE_TLDS`, a deliberately short list: two-letter TLDs that collide with
# ordinary English after a missing space ("mail id.convey", "Si.como no") are
# excluded, and that exclusion is right for what URL_RE is for. The cost,
# measured in `reports/adversarial.md` section 3d, is that a lure opts out of
# all 12 structural features by dropping `http://` and registering on `.co`:
# 1,720 of 2,459 NC State training campaigns with a parsed host lose it that
# way, for the price of a domain.
#
# This pattern widens only the bare-domain branch, to any dotted token, and
# hands the decision about whether that token is a registrable domain to the
# public suffix list instead of to a TLD list. Nothing is curated, so nothing
# is selected on - the cost is that missing-space artifacts whose tail happens
# to be a real TLD (`.you`, `.so`, `.love`) now parse as hosts, which is a
# measured cost rather than an assumed one.
#
# `data.URL_RE` is NOT touched. It decides `has_url`, `mask()` and the dedup
# and campaign keys every report counts with.
URL_RE_ANY_TLD = re.compile(
    r"""(?xi)
    (?:
        (?:https?://|www\.)[^\s<>"']+               # explicit scheme or www host
      | \b
        [a-z0-9](?:[a-z0-9-]*[a-z0-9])?             # label
        (?:\.[a-z0-9-]+)+                           # at least one more label
        (?:/[^\s<>"']*)?                            # optional path
    )
    """
)


def _host_at(text: str, off: int) -> str | None:
    """Host actually contacted by the URL starting at `off`, or None.

    Reads from `text`, not from URL_RE's matched span, because that span is
    too short for the case this whole module exists to catch: the bare-TLD
    branch stops at the first recognised TLD, so `anz.com.au.verify42.ga`
    matches only as `anz.com.au`. Reading host characters from the text and
    then trimming to a valid suffix recovers the real registrant.

    Userinfo is why this is not just `HOSTCHARS.match(text, off)`, which was
    the previous implementation. `HOSTCHARS` stops at `@`, so
    `https://commbank.com.au@evil.ru/login` returned `commbank.com.au` - the
    credentials - while a browser contacts `evil.ru`. That cleared the
    structural override on a link resolving to the attacker. The authority is
    resolved the way a browser does it: take what follows the LAST `@`, then
    drop the port.
    """
    am = AUTHORITY_CHARS.match(text, off)
    if not am:
        return None
    authority = am.group(0)
    if "@" in authority:
        # Last `@` wins; anything before it is credentials, not a host.
        authority = authority.rsplit("@", 1)[1]
    authority = authority.split(":", 1)[0]
    hm = HOSTCHARS.match(authority)
    if not hm:
        return None
    return _trim_to_valid_suffix(hm.group(0).lower().strip("."))


def hosts(text: str, *, any_tld: bool = False) -> list[str]:
    """Hosts of every URL in `text`.

    `any_tld=False` is arm D, the deployed behaviour, and is byte-for-byte
    what it always was. `any_tld=True` swaps `data.URL_RE` for
    `URL_RE_ANY_TLD` so a scheme-less host is parsed whatever its TLD; see
    that pattern's comment for why the default cannot simply be changed.

    Reads the host from URL_RE's matched span, but does NOT trust the span's
    extent in either direction.

    Too short: the bare-TLD branch stops at the first recognised TLD, so
    `anz.com.au.verify42.ga` matches only as `anz.com.au` - which inverts the
    verdict, because the registered domain is `verify42.ga` and the brand is
    just a subdomain prefix. A real NC State campaign does exactly this -
    but the hostname written here is invented. The campaign it is modelled
    on belongs to the held-out Australian set, and held-out text has no
    business sitting in the parser it shaped, or in the tests for it.
    `_trim_to_valid_suffix` handles the mirror case, a sentence running
    straight on from a link.

    Too long: the scheme branch's `[^\\s<>"']+` is greedy and swallows a
    following link, so `a.com,https://b.net` arrives as one match and `b.net`
    was never examined at all. Each span is therefore re-split at every url
    beginning inside it.

    URL_RE itself is left alone. It is fine for its own jobs - `has_url`,
    masking, dedup keys - and it feeds the whole corpus pipeline, so widening
    it to fix host reading would move numbers that have nothing to do with
    hosts.
    """
    out = []
    ex = _extractor() if any_tld else None
    for m in (URL_RE_ANY_TLD if any_tld else URL_RE).finditer(text):
        span = m.group(0)
        # Offsets, in `text`, of every url beginning inside this span. A span
        # usually holds exactly one; a greedy match holds more. A `www.` that
        # directly follows `://` is the host of the scheme already counted,
        # not a second url - without that test, `http://www.x.com` yields its
        # host twice and inflates `n_urls`.
        starts = [m.start() + mm.start() for mm in URL_START.finditer(span)
                  if text[max(0, m.start() + mm.start() - 3):
                          m.start() + mm.start()] != "://"]
        if m.start() not in starts:
            starts.insert(0, m.start())
        for start in starts:
            sm = SCHEME.match(text, start)
            # Only the WIDE pattern's bare branch needs policing. The
            # `https?://` and `www.` branches are identical in both patterns,
            # so anything reached through them must behave exactly as arm D
            # behaves or the two arms differ for no reason.
            bare = any_tld and URL_START.match(text, start) is None
            if bare:
                # An email local part is a dotted token followed by `@`.
                # `_host_at` reads the authority through the `@` and returns
                # the mail domain, which `finditer` then matches again on its
                # own - `john.smith@gmail.com` yielded gmail.com twice and
                # doubled `n_urls`. The narrow pattern never saw this because
                # `smith` is not a TLD in `_BARE_TLDS`.
                me = URL_RE_ANY_TLD.match(text, start)
                if me and text[me.end():me.end() + 1] == "@":
                    continue
            # A bare start has no scheme by construction - URL_START did not
            # match there. Consulting SCHEME anyway reads one in, because its
            # pattern `[a-z][a-z0-9+.-]*://` allows dots in the scheme name:
            # where a sentence runs straight into a link, "below.https://host"
            # parses as scheme "below.https" and hands back the host, which
            # the next match then finds again. Arm D never saw this because
            # `https` is not a TLD in `_BARE_TLDS`, so the span never existed.
            h = _host_at(text, start if bare else (sm.end() if sm else start))
            if not h:
                continue
            if bare and not ex(h).suffix:
                # The narrow pattern needed no validity test: its bare branch
                # could only match a known TLD, so anything it produced was a
                # domain. The wide one matches `4.87` and `e.g` too, and
                # `_trim_to_valid_suffix` hands back its input unchanged when
                # nothing validates, so the check has to be explicit.
                #
                # Scheme and `www.` hosts are deliberately NOT gated. An IPv4
                # literal has no public suffix, so gating them dropped
                # `http://203.0.113.5/login` entirely: `host_is_ip` would have
                # been fitted on nothing but zeros, and a raw-IP link would
                # have blinded this arm completely - the same free bypass this
                # arm exists to close, reintroduced by its own fix.
                continue
            out.append(h)
    return out


def features(text: str, *, any_tld: bool = False) -> dict[str, float]:
    ex = _extractor()
    hs = hosts(text, any_tld=any_tld)
    low = text.lower()
    f = {k: 0.0 for k in FEATURES}
    f["n_urls"] = float(len(hs))
    f["confusable_word"] = float(bool(CONFUSABLE.search(text)))
    if not hs:
        # No link: brand mismatch is not evidence either way, leave it 0.
        return f

    regdoms, subs = set(), []
    for h in hs:
        if IPV4.match(h):
            f["host_is_ip"] = 1.0
            continue
        r = ex(h)
        rd = f"{r.domain}.{r.suffix}" if r.suffix else r.domain
        regdoms.add(rd)
        subs.append(r.subdomain)
        f["max_subdomain_depth"] = max(
            f["max_subdomain_depth"], float(len([p for p in r.subdomain.split(".") if p])))
        if "-" in r.domain:
            f["domain_has_hyphen"] = 1.0
        if any(c.isdigit() for c in r.domain):
            f["domain_has_digit"] = 1.0
        if rd in SHORTENERS:
            f["has_shortener"] = 1.0
        if r.suffix and r.suffix not in {
                "com", "com.au", "org", "net", "gov.au", "edu.au", "org.au", "au"}:
            f["nonstandard_tld"] = 1.0

    # Subdomain labels, for spotting a brand used as a prefix someone else owns.
    sub_labels = {lab for sub in subs for lab in re.split(r"[.\-_]", sub) if lab}
    named_brands = []
    for brand, legit in BRANDS.items():
        token = brand.replace(" ", "")
        in_subdomain = token in sub_labels or (
            len(token) >= 5 and any(token in lab for lab in sub_labels))
        named = bool(BRAND_RE[brand].search(low)) or in_subdomain
        if not named:
            continue
        named_brands.append(brand)
        if regdoms & legit:
            # Brand named AND a domain actually registered to it. This is an
            # EXONERATING signal and needs its own feature: without it,
            # brand_mismatch=0 would mean both "verified brand" and "no brand
            # mentioned at all", so the model could never use it to clear a
            # legitimate message.
            f["brand_verified"] = 1.0
            continue
        f["brand_mismatch"] = 1.0
        if in_subdomain:
            f["brand_in_subdomain"] = 1.0

    # STRICT verification, for use as an override rather than a vote.
    #
    # `brand_verified` alone is not safe to act on: it fires when ANY url in
    # the message is registered to the named brand, so an attacker neutralises
    # it by pasting one genuine link beside the malicious one. Strict
    # verification additionally requires that EVERY url resolves to a domain
    # belonging to a brand the message names, or to a short neutral list, and
    # that nothing structurally suspicious appears anywhere.
    trusted = set(NEUTRAL_DOMAINS)
    for b in named_brands:
        trusted |= BRANDS[b]
    if (named_brands and regdoms and regdoms <= trusted
            and not f["brand_mismatch"] and not f["brand_in_subdomain"]
            and not f["has_shortener"] and not f["host_is_ip"]
            and not f["confusable_word"]):
        f["brand_verified_strict"] = 1.0
    return f


def matrix(texts, *, any_tld: bool = False) -> list[list[float]]:
    return [[features(t, any_tld=any_tld)[k] for k in FEATURES] for t in texts]
