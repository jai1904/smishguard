"""Perturbation operators for the adversarial harness.

Every operator here is something attackers were observed doing in the NC State
corpus, applied at the intensity they were observed using. That constraint is
the whole point: an operator nobody uses measures an attack nobody is mounting.

Counted per campaign, not per message, because one bulk operation can repeat a
single shape tens of thousands of times. `smishguard.homoglyph` splits the
corpus's Cyrillic messages into the three unrelated populations they actually
are; only the third is a cross-script attack on running text:

  shape                                 messages  campaigns  words substituted
                                                             (median / max)
  ASCII, capital I for l (`deIivery`)         84         37          1 /  3
  ASCII, lowercase l in caps (`BENDlGO`)      30         13          1 /  1
  cross-script, ticker only (`USDT`)      12,740        287          1 /  4
  cross-script, running prose             8          5          4 / 24
  pad_whitespace                           2,665        n/a            n/a
  route_suffix                               252        n/a            n/a

The two cross-script rows matter separately. The ticker row is one crypto
operation disguising four letters of a currency symbol and nothing else, so its
median of one substituted word says nothing about prose. The prose row - Truist,
Evri, UPS - substitutes a median 45% of a message's words and up to 92%. So
`homoglyph_script` at `n_words=1` models the ticker family, and the all-prose
setting models the only cross-script attack on prose this corpus contains.
An earlier version of this file reported "10,819 messages, median 1 word" for
all cross-script attacks together; that was the ticker family's shape being
read as everyone's.

Links are never substituted: a homoglyphed hostname does not resolve, and all
five prose campaigns keep their URL in ASCII. `homoglyph_script_and_url` breaks
that rule on purpose, to price the URL features; it is not an attack anyone can
mount. `tld_swap` is the mountable version of the same idea - it leaves the link
working and merely registers it somewhere else.

`tld_swap_unlisted` is the same move onto `.co`, and it is strictly stronger
against the deployed arm: a scheme-less host on a TLD outside `data._BARE_TLDS`
is matched by nothing, so all 12 structural URL features read zero while the
link still works. `.ru` is in that list and `.co` is not, which is the whole
difference, and it is free either way.
"""
from __future__ import annotations

import random
import re
import unicodedata

# Latin -> lookalike. Drawn from the pairs seen in the corpus, then completed by
# hand across the alphabet: 15 of the 26 entries below appear in the real
# cross-script campaigns, and 11 (В К М Н О Р С У Х х ј) do not. Completing it
# makes the operator slightly stronger than anything observed, which is the safe
# direction for a robustness measurement - but it is no longer purely observed,
# and `homoglyph_script` should not be described as if it were.
ASCII_HOMOGLYPH = {"l": "I"}                    # deIivery, disabIed, appIepay
SCRIPT_HOMOGLYPH = {                             # Cyrillic/Greek lookalikes
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "s": "ѕ", "x": "х",
    "y": "у", "i": "і", "j": "ј", "n": "п", "r": "г", "h": "һ", "b": "Ь",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
}
WORD = re.compile(r"[A-Za-z]{4,}")
# Tokens that carry the link. Attackers do NOT substitute inside these: all five
# real cross-script prose campaigns keep the URL in pure ASCII, because a
# homoglyphed host does not resolve. (Punycode IDN homographs are registrable
# and do resolve - that is a real attack class - but it is not this one, and an
# operator that mutates every character including the TLD cannot be mounted at
# all.) An operator that mutated the link would destroy every URL feature at
# once and overstate fragility, so this one does not.
URL_TOKEN = re.compile(r"https?://|\b[A-Za-z0-9-]+\.[A-Za-z]{2,}\b")


def _is_link_token(tok: str) -> bool:
    """Does this whitespace-delimited token carry a link?

    Deliberately crude and greedy: the whole token is protected, so a host like
    `commbank-secure.id-check.com` is left alone in one piece. A narrower
    pattern matched only the `check.com` tail and let the operator mutate
    `commbank-secure`, which would have broken the link after all.
    """
    return bool(URL_TOKEN.search(tok))


def _protected(text: str) -> set[str]:
    """Words that occur inside a link token and so must not be touched."""
    out: set[str] = set()
    for tok in re.findall(r"\S+", text):
        if _is_link_token(tok):
            out.update(WORD.findall(tok))
    return out


def _target_words(text: str, n: int, table: dict[str, str]) -> list[str]:
    """The n longest substitutable words.

    Attackers target content words - `deIivery`, `disabIed`, `appIepay` - not
    function words, so length is a reasonable stand-in for what they pick. It is
    deliberately not "the word the model weights most": that would assume the
    attacker can read the model.

    The sort key is a TOTAL order, and has to be. Sorting only on length left
    equal-length words in whatever order `set` iteration produced, which varies
    between processes under hash randomisation, so at n=1 the harness could
    substitute a different word on each run. That made every `1 word` row in
    `reports/adversarial.md` irreproducible - two runs of the same script
    disagreed by a few campaigns. Alphabetical is an arbitrary tie-break, but
    an arbitrary fixed one is the point.
    """
    safe = _protected(text)
    cands = [w for w in WORD.findall(text)
             if any(c in table for c in w) and w not in safe]
    return sorted(set(cands), key=lambda w: (-len(w), w))[:n]


def homoglyph_ascii(text: str, n_words: int = 1) -> str:
    """Capital I in place of lowercase l. The corpus's 84-message shape."""
    out = text
    for w in _target_words(text, n_words, ASCII_HOMOGLYPH):
        out = out.replace(w, w.replace("l", "I", 1))
    return out


def homoglyph_script(text: str, n_words: int = 1) -> str:
    """Cyrillic/Greek lookalikes, `n_words` of them.

    At the default of one word this models the ticker family - 287 campaigns
    that disguise a currency symbol and leave the prose alone. It is NOT the
    shape of the corpus's attacks on running text; for that see
    `homoglyph_script_max`, which is the observed intensity there.
    """
    out = text
    for w in _target_words(text, n_words, SCRIPT_HOMOGLYPH):
        out = out.replace(w, "".join(SCRIPT_HOMOGLYPH.get(c, c) for c in w))
    return out


def homoglyph_script_max(text: str) -> str:
    """Every eligible PROSE word, link left intact. The observed prose intensity.

    This is the Truist/Evri/UPS shape: the message body is unreadable to a
    tokeniser while the link still resolves. Those five campaigns substitute a
    median 50% of their words and up to 92%, so this is the typical setting for
    a cross-script attack on prose rather than an extreme one.
    """
    return homoglyph_script(text, n_words=10_000)


def homoglyph_script_and_url(text: str) -> str:
    """Substitute in the link as well. NOT an attack anyone can mount.

    Kept only to quantify what the URL features are worth: it zeroes all of
    them at once, which is why the realistic operator above leaves links alone.
    """
    out = []
    for tok in re.split(r"(\s+)", text):
        out.append("".join(SCRIPT_HOMOGLYPH.get(c, c) for c in tok)
                   if tok.strip() else tok)
    return "".join(out)


def pad_whitespace(text: str) -> str:
    """Double the spaces between words. 2,665 messages do this."""
    return re.sub(r" ", "  ", text)


def route_suffix(text: str, seed: int = 0) -> str:
    """Append a junk `route:N` tag, as 252 messages do."""
    return f"{text} route:{random.Random(seed).randint(1, 9)}"


def tld_swap(text: str, tld: str = "ru") -> str:
    """Host the same attack under a different top-level domain.

    The cheapest move an attacker has, and the only one here that costs nothing
    at all: it is a registrar choice, the link still resolves, and the message
    reads identically. 77.9% of this corpus's campaigns use a `.com` host, so
    the other 22.1% are the observed evidence that the alternative is available.

    It exists because `com` is the single heaviest feature the shipped model
    has - coefficient 4.98 against an idf of 4.41 - and after the prose has
    been homoglyphed it is very often the ONLY feature left. Composed with
    `homoglyph_script_max` it is the attack this harness could not otherwise
    see: both halves mountable, neither breaking the link.
    """
    return re.sub(r"\.com\b", f".{tld}", text, flags=re.I)


def tld_swap_unlisted(text: str) -> str:
    """`tld_swap`, but onto a TLD the bare-domain branch does not recognise.

    Costs an attacker exactly what `.ru` costs - a registrar choice - and
    additionally switches off every structural URL feature. `data.URL_RE`
    matches a scheme-less host only when its TLD is in `_BARE_TLDS`, which
    deliberately excludes two-letter TLDs that collide with ordinary words
    after a missing space. `.co` is one of them, so `urlfeat.hosts` returns
    nothing and all 12 features read zero on a message that still carries a
    working link.

    Measured 2026-12-13 on the deployed arm D: the ATO probe message scores
    0.997 on `.com`, 0.997 on `.net`, 0.992 on `.xyz` and **0.215** on `.co`.
    This is why `.ru` was not the worst mountable case for arm D - `ru` is in
    the list, so the swap leaves the URL block intact and only removes the
    `com` token.

    Which of the two is worse depends on the model, so neither is labelled
    "the worst case" any more. Against the text-only arms `.ru` is worse,
    because `ru` carries its own positive weight from the 2012 corpus; against
    the arms that read the link, `.co` is worse, because it deletes the
    evidence rather than changing it. Composed with all-prose homoglyphing:
    arm A 21.4% under `.ru` against 83.5% under `.co`, arm D 90.3% against
    78.6%. Adding URL features therefore trades a natural-distribution gain
    for a new way to be blinded - arm D's 78.6% is below arm C's 85.5%, and
    arm C never had the features to switch off.
    """
    return tld_swap(text, tld="co")


def homoglyph_prose_and_tld(text: str) -> str:
    """Prose substituted, link working, host elsewhere, URL features intact."""
    return tld_swap(homoglyph_script_max(text))


def homoglyph_prose_and_tld_unlisted(text: str) -> str:
    """The worst mountable case: the above, with the URL block blinded too."""
    return tld_swap_unlisted(homoglyph_script_max(text))


OPERATORS = {
    "homoglyph_ascii, 1 word (observed)": homoglyph_ascii,
    "homoglyph_script, 1 word (ticker family's shape)": homoglyph_script,
    "homoglyph_script, all prose (observed in prose)": homoglyph_script_max,
    "tld_swap .com -> .ru (mountable, free)": tld_swap,
    "tld_swap .com -> .co (free, blinds the url block)": tld_swap_unlisted,
    "homoglyph prose + tld_swap .ru (mountable)": homoglyph_prose_and_tld,
    "homoglyph prose + tld_swap .co (mountable, blinds url block)":
        homoglyph_prose_and_tld_unlisted,
    "homoglyph_script + link (NOT mountable)": homoglyph_script_and_url,
    "pad_whitespace": pad_whitespace,
    "route_suffix": route_suffix,
}


def script_mixed_word(text: str) -> bool:
    """Does any single word mix two scripts? The cross-script homoglyph tell.

    A genuine Russian word is wholly Cyrillic, so mixing inside one token is
    what distinguishes disguised Latin from real foreign-language text. NFKC
    first, so mathematical alphanumerics - styled Latin - do not count.
    """
    def script_of(ch: str) -> str | None:
        name = unicodedata.name(ch, "")
        for s in ("LATIN", "CYRILLIC", "GREEK", "COPTIC", "CHEROKEE", "DESERET",
                  "ARMENIAN"):
            if s in name:
                return s
        return None

    for tok in re.findall(r"\S+", unicodedata.normalize("NFKC", text)):
        if len({script_of(c) for c in tok if c.isalpha()} - {None}) > 1:
            return True
    return False
