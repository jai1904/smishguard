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
