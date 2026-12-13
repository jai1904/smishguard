"""Regression tests for host extraction, which the override rests on.

`StructuralOverride` forces p=0 whenever `brand_verified_strict` holds, and it
is one-directional: it can only clear a message. That makes host extraction
the whole trust boundary. If `hosts()` can be talked into naming a domain the
browser will not contact, the override clears a scam.

Two shapes did exactly that until 2026-12-13, and both were found by porting
this module to Swift rather than by reading it:

    https://commbank.com.au@evil.ru/login        -> host read as commbank.com.au
    https://commbank.com.au,https://evil.ru/x    -> second link never examined

Neither appears in any corpus here - 0 of 18,725 messages across the public,
NC State and private sets - so no measured number moved when they were fixed.
That is also why nothing caught them: every test case came from data, and the
data contains no adversarial URL syntax at all.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smishguard.urlfeat import features, hosts  # noqa: E402

STRICT = "brand_verified_strict"


@pytest.mark.parametrize("text,expected", [
    # userinfo: the host is what follows the LAST '@'
    ("see https://commbank.com.au@evil.ru/login", ["evil.ru"]),
    ("see https://user:pw@anz.com.au/path", ["anz.com.au"]),
    # a greedy match must not hide the second link
    ("https://commbank.com.au,https://evil.ru/x",
     ["commbank.com.au", "evil.ru"]),
    # a port is not part of the host
    ("https://commbank.com.au:8443/login", ["commbank.com.au"]),
    # the span URL_RE matches is too SHORT here: the bare-TLD branch stops at
    # `au`, and the real registrant is secure93.ga
    ("ANZ: https://anz.com.au.secure93.ga/login", ["anz.com.au.secure93.ga"]),
    # ...and too LONG here: a sentence running straight on from a link
    ("track at auspost.com.au.Track your parcel", ["auspost.com.au"]),
    # a scheme's own www host is one url, not two
    ("win at http://www.urawinner.com now", ["www.urawinner.com"]),
    ("go to www.bubbletext.com", ["www.bubbletext.com"]),
])
def test_hosts(text, expected):
    assert hosts(text) == expected


@pytest.mark.parametrize("text", [
    "CommBank: verify now https://commbank.com.au@evil.ru/login",
    "CommBank: verify https://commbank.com.au,https://evil.ru/login",
    "CommBank https://commbank.com.au and https://evil.ru/x",
    "AusPost: track https://user:pw@auspost.com.au.evil.ru/t",
])
def test_override_cannot_be_tricked_into_clearing(text):
    """Every one of these resolves to an attacker domain in a browser."""
    assert features(text)[STRICT] == 0.0, f"override would clear: {text}"


@pytest.mark.parametrize("text", [
    "AusPost: your parcel is ready. Track at https://auspost.com.au/track",
    "CommBank: card approved. Details at https://commbank.com.au",
    "Apple: get the app at https://apps.apple.com/au/app and https://apple.com",
])
def test_honest_messages_still_clear(text):
    """The fix must not cost the thing the override is for.

    Without this, closing the bypass by refusing to verify anything would
    look like a pass.
    """
    assert features(text)[STRICT] == 1.0, f"should clear: {text}"


def test_decoy_link_does_not_clear():
    """Why the override uses strict verification and not brand_verified."""
    decoy = ("CommBank alert: verify now at https://commbank-secure.id-check.com "
             "or read more at https://commbank.com.au")
    f = features(decoy)
    assert f["brand_verified"] == 1.0, "the genuine link should still register"
    assert f[STRICT] == 0.0, "a decoy link must not clear the message"


# --- arm F: urlfeat's own url pattern (any_tld=True) ---------------------
#
# Every one of these pins a defect the first version of arm F actually had.
# None was caught by a test: they were found by asserting invariants over all
# 18,725 real messages, after the arm had already been measured and committed.


def test_any_tld_parses_a_bare_host_on_an_unlisted_tld():
    """The whole point: `.co` is not in `_BARE_TLDS`, so arm D sees nothing."""
    lure = "ATO: pay now at ato-gov.pay-now.co"
    assert hosts(lure) == []
    assert hosts(lure, any_tld=True) == ["ato-gov.pay-now.co"]


def test_any_tld_keeps_ip_literal_hosts():
    """An IPv4 host has NO public suffix.

    The suffix gate that rejects `4.87` and `e.g` therefore rejected
    `203.0.113.5` too when it was applied to scheme hosts as well as bare
    ones. That fitted `host_is_ip` on nothing but zeros and handed an
    attacker a total bypass of the arm built to close one - so the gate
    applies to bare matches only.
    """
    ip = "verify at http://203.0.113.5/login"
    assert hosts(ip, any_tld=True) == hosts(ip) == ["203.0.113.5"]
    assert features(ip, any_tld=True)["host_is_ip"] == 1.0


def test_any_tld_does_not_count_an_email_as_a_url():
    """`john.smith` is a dotted token, and the authority reads through `@`.

    Both halves then resolved to the mail domain, so `n_urls` read 2 where
    arm D reads 1. Arm D never saw it because `smith` is not a TLD.
    """
    for text in ["mail john.smith@gmail.com", "write to a.b@foo.com"]:
        assert (hosts(text, any_tld=True) == hosts(text)), text
        assert features(text, any_tld=True)["n_urls"] == 1.0, text


def test_any_tld_handles_a_sentence_running_into_a_link():
    """`SCHEME` is `[a-z][a-z0-9+.-]*://` and dots are in that class.

    So "below.https://host" parsed as scheme "below.https", returned the
    host, and the next match returned it again. A bare start has no scheme by
    construction, so SCHEME is not consulted for one.
    """
    text = ("verification can be done via the link "
            "below.https://trust-w.ingress-x.ewp.live/center/a.html now")
    assert hosts(text, any_tld=True) == ["trust-w.ingress-x.ewp.live"]
    assert features(text, any_tld=True)["n_urls"] == 1.0


def test_any_tld_still_resolves_userinfo_the_way_a_browser_does():
    """The override bypass must stay closed in the wider pattern too."""
    attack = "x https://commbank.com.au@evil.ru/login"
    assert hosts(attack, any_tld=True) == ["evil.ru"]
    assert features(attack, any_tld=True)[STRICT] == 0.0


@pytest.mark.parametrize("text", [
    "unpaid toll of $4.87 due now",
    "e.g. nothing to see here",
    "call 1800 123 456 or 0.50 per min",
])
def test_any_tld_rejects_dotted_tokens_that_are_not_domains(text):
    """The wide pattern matches these; the suffix list is what refuses them."""
    assert hosts(text, any_tld=True) == []


def test_any_tld_finds_every_host_arm_d_finds():
    """Arm F does not lose a host arm D was already finding.

    Checked over all 18,725 real messages when the arm was built - 0 failures
    - and these are the shapes that check covers, kept runnable without the
    corpora. It is a property of this data, not of the patterns: the test
    below shows the subset relation failing by design on a path decoy, where
    arm D's host is a path segment arm F correctly declines to report.
    """
    for text in [
        "AusPost: track at https://auspost.com.au/track",
        "anz.com.au.secure93.ga/login now",
        "win at http://www.urawinner.com now",
        "https://commbank.com.au:8443/login",
        "https://a.com,https://b.net",
        "verify at http://203.0.113.5/login",
    ]:
        assert set(hosts(text)).issubset(set(hosts(text, any_tld=True))), text


def test_any_tld_corrects_a_path_decoy_arm_d_reads_as_the_host():
    """The `.co` swap does not merely blind arm D - it can invert its verdict.

    `data.URL_RE`'s bare branch stops at the first TLD it knows. Given
    `attacker.co/my.gov.au/verify` it cannot match `.co`, so it matches
    `my.gov.au` instead - a path segment, not the authority - and arm D
    reports the government domain as the host. `brand_verified` and
    `brand_verified_strict` both fire, worth -0.61 and -0.82 in the deployed
    model, and under arm E the override would have cleared the message while
    the browser went to the attacker's domain.

    Found by asserting a subset invariant over the parity fixture, whose
    adversarial rows apply the swap to every campaign. Prevalence of the flip
    in the non-Australian NC State corpus: 0 of 3,145 campaigns, because it
    needs a brand's genuine domain sitting in the path. The rows that exposed
    it belong to the held-out Australian set, so they are not quoted and
    nothing was measured on them - the strings below are synthetic, and arm F
    was chosen beforehand from training-split evidence only.
    """
    for text, decoy, real in [
        ("myGov: action needed, open phish-example.co/my.gov.au/verify",
         "my.gov.au", "phish-example.co"),
        ("ATO notice: pay at not-the-ato.co/ato.gov.au/pay",
         "ato.gov.au", "not-the-ato.co"),
        ("AusPost: reschedule at parcel-decoy.co/auspost.com.au/track",
         "auspost.com.au", "parcel-decoy.co"),
    ]:
        assert hosts(text) == [decoy], f"arm D should still misread: {text}"
        assert hosts(text, any_tld=True) == [real], text
        d = features(text)
        assert d["brand_verified"] == 1.0, text
        assert d[STRICT] == 1.0, text
        f = features(text, any_tld=True)
        assert f["brand_verified"] == 0.0, text
        assert f[STRICT] == 0.0, text
        assert f["brand_mismatch"] == 1.0, text
