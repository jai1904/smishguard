"""Sender-ID signals, grounded in Australian regulation rather than fitted.

Why this is not a learned feature
---------------------------------
Sender format alone - four categories, no message text - separates the author's
legitimate corpus from the NC State phishing at 89.0% balanced accuracy. That
number is worthless twice over.

First it is partly mechanical. `scripts/extract_personal_sms.py` keeps only
senders matching `glob '*[A-Za-z]*' or length <= 6`, a privacy filter that
excludes personal contacts, who arrive as long numbers. So the legitimate class
contains 0% long numbers *by construction*. A classifier handed a category that
occurs in one class and never in the other will separate them; that is
arithmetic.

Second, the remainder is collection locale. US carriers do not support
alphanumeric sender IDs for domestic SMS, so US A2P traffic uses long and
toll-free codes whether it is a bank or a scammer, and the NC State corpus is
US-collected. The comparison is substantially Australia-versus-America. Using
it would repeat the source confound in `reports/source_audit.md`.

What is defensible instead
--------------------------
For an Australian deployment, sender format carries real meaning under the
Telecommunications (SMS Sender ID Register) Industry Standard 2025. Since
1 July 2026 any telco sending, transiting or terminating SMS to Australian
numbers with an alphanumeric sender ID must participate in the ACMA register,
and organisations must register the identifiers they use. Messages sent from
telephone numbers are explicitly outside the scheme.

One consequence a filter can use, and one tempting inference the data refutes:

  1. USABLE. A message whose body claims to be a brand, but which arrives from
     a raw phone number, is claiming an identity that is not in the register -
     the cheap route, taken precisely because the register does not cover
     numbers.

  2. REFUTED. "An alphanumeric sender ID is therefore trustworthy." It is not,
     and this is measured. The NC State corpus holds 610 messages impersonating
     Australian institutions in 203 distinct campaigns; 129 of them (63.5%)
     arrived from an alphanumeric sender ID, and 20.2% rotate format inside a
     single run. The corpus predates the register, and closing that path is the
     register's whole purpose - but a register is never perfectly enforced, and
     nothing here licenses treating an alphanumeric sender as exoneration.

So the sender may only ever RAISE suspicion, never clear a message. That is the
mirror image of `urlfeat.brand_verified_strict`, which may only ever clear one.
Neither is allowed to be the sole reason a message is condemned or absolved.

Status: NOT shipped, and its cost is NOT zero
---------------------------------------------
Rule 1 reaches 15.8% of the 203 Australian-targeted campaigns above. Its
false-positive cost is **unmeasured and unmeasurable with the current corpus**,
because the only sender format it fires on is the one the extraction filter
removed - so the 0 hits across 6,266 legitimate messages test nothing.

First principles say that cost is real: alphanumeric sender IDs are one-way by
design and cannot receive replies, so any business running two-way SMS
(appointment confirmations, "reply Y to confirm", customer service) must send
from a number. Those messages name the brand and arrive from a number, which is
exactly this rule's trigger. Pricing it needs an extraction that keeps
long-number senders and separates businesses from personal contacts some other
way, which is a privacy problem rather than an engineering one.

See `reports/sender.md`.
Reference: https://www.acma.gov.au/sms-sender-id-register
"""
from __future__ import annotations

import re

from .urlfeat import BRAND_RE

ALPHANUMERIC = "alphanumeric"
SHORTCODE = "shortcode"
LONG_NUMBER = "long_number"
EMPTY = "empty"

_DIGITS_ONLY = re.compile(r"^\+?[\d\s()-]+$")


def sender_kind(sender: str | None) -> str:
    """Classify a sender ID by format.

    Short codes and alphanumeric IDs are allocated; long numbers are not. The
    6-digit cutoff follows the Australian government's own description of a
    short code as "a special 5 or 6 digit number". Known limitation: a 10-digit
    premium-rate number (190x) is allocated too, but is classified here as a
    long number. It is not a format legitimate brand notifications use, so the
    misfiling is accepted rather than special-cased.
    """
    s = (sender or "").strip()
    if not s:
        return EMPTY
    if re.search(r"[A-Za-z]", s):
        return ALPHANUMERIC
    if _DIGITS_ONLY.match(s):
        digits = re.sub(r"\D", "", s)
        return SHORTCODE if len(digits) <= 6 else LONG_NUMBER
    return EMPTY


def brands_claimed(text: str) -> list[str]:
    """Brands the message body claims to be, by name."""
    low = text.lower()
    return [b for b, rx in BRAND_RE.items() if rx.search(low)]


def unregistered_brand_claim(text: str, sender: str | None) -> bool:
    """A brand is named in the body, but the sender is a raw phone number.

    Under the ACMA register a brand sending to an Australian number uses a
    registered alphanumeric sender ID. A long number claiming to be a brand
    is claiming an identity outside the scheme. Deliberately does NOT fire on
    short codes, which are allocated, or on empty senders, where there is
    nothing to reason about.
    """
    return sender_kind(sender) == LONG_NUMBER and bool(brands_claimed(text))
