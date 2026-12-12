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
    "commbank": {"commbank.com.au", "cba.com.au"},
    "netbank": {"commbank.com.au"},
    "anz": {"anz.com", "anz.com.au"},
    "westpac": {"westpac.com.au"},
    "nab": {"nab.com.au"},
    "suncorp": {"suncorp.com.au"},
    "bendigo": {"bendigobank.com.au"},
    "auspost": {"auspost.com.au"},
    "australia post": {"auspost.com.au"},
    "mygov": {"my.gov.au", "servicesaustralia.gov.au", "humanservices.gov.au"},
    "ato": {"ato.gov.au"},
    "medicare": {"servicesaustralia.gov.au", "medicare.gov"},
    "linkt": {"linkt.com.au"},
    "e-toll": {"linkt.com.au"},
    "telstra": {"telstra.com", "telstra.com.au"},
    "optus": {"optus.com.au"},
    "vodafone": {"vodafone.com.au"},
    "paypal": {"paypal.com", "paypal.com.au"},
    "apple": {"apple.com", "icloud.com"},
    "amazon": {"amazon.com", "amazon.com.au", "amzn.to"},
    "netflix": {"netflix.com"},
    "dhl": {"dhl.com", "dhl.de"},
    "fedex": {"fedex.com"},
    "usps": {"usps.com"},
    "ups": {"ups.com"},
    "uber": {"uber.com", "ubereats.com", "t.uber.com"},
    "coinbase": {"coinbase.com"},
    "binance": {"binance.com"},
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "rebrand.ly", "shorturl.at", "t.ly", "tiny.cc",
    "bl.ink", "lnkd.in", "tx.vc", "u.to", "v.gd", "s.id", "qr.ae",
}

IPV4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://", re.I)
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


def hosts(text: str) -> list[str]:
    """Hosts of every URL in `text`.

    Does NOT use the span URL_RE matched. That pattern stops at the first
    recognised bare TLD, so `anz.com.au.secure93.ga` is captured as
    `anz.com.au` - which inverts the verdict, because the registered domain
    is `secure93.ga` and the brand is just a subdomain prefix. A real
    phishing message in the NC State corpus does exactly this. URL_RE is
    fine for its own job (has_url, masking), where truncation is harmless;
    it is not safe to read a host from.
    """
    out = []
    for m in URL_RE.finditer(text):
        off = m.start()
        sm = SCHEME.match(m.group(0))
        if sm:
            off += sm.end()
        hm = HOSTCHARS.match(text, off)
        if not hm:
            continue
        out.append(_trim_to_valid_suffix(hm.group(0).lower().strip(".")))
    return out


def features(text: str) -> dict[str, float]:
    ex = _extractor()
    hs = hosts(text)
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

    sub_blob = " ".join(subs)
    named_brands = []
    for brand, legit in BRANDS.items():
        named = brand in low or brand.replace(" ", "") in sub_blob.replace("-", "")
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
        if brand.replace(" ", "") in sub_blob.replace("-", "").replace(".", ""):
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


def matrix(texts) -> list[list[float]]:
    return [[features(t)[k] for k in FEATURES] for t in texts]
