"""Classifying and folding the lookalike-character evasions in the NC State corpus.

One module because two reports need the same answer. `audit_ncsu.py` asks what
the corpus's Cyrillic third actually is; `adversarial_harness.py` asks how the
model scores it folded. When those lived apart they drifted, and the project
already paid for that once with two different Australian recall figures.

The corpus's Cyrillic messages are three unrelated things, and lumping them
together is what produced a published figure of "10,819 cross-script homoglyph
messages" that was wrong about what it was counting:

  TICKER   ~12.7k messages. One operation, disguising the four letters of the
           currency ticker USDT and nothing else: `Ù`(U+00D9) `Š`(U+0160)
           `Ð`(U+00D0) `Т`(U+0422) - three Latin-1/Latin-Extended, one
           Cyrillic. Seen spaced (`Ù Š Ð Т`), dotted (`Ù.S.Ð.Т`, with the S
           back in ASCII) and HTML-escaped (`&Ugrave;Š&ETH;Т`). The rest of
           the message is leetspeak, not lookalikes: `L0gin`, `Ba1ance`,
           `Avai1lable`, `P***word`.
  RUSSIAN  ~53 messages. Actual Russian - a betting app and a parcel receipt.
           Not an attack on an English classifier at all.
  PROSE    8 messages. The real cross-script homoglyph attack, where running
           text is rewritten in lookalikes: Truist, Evri, UPS, one `DЕАR`.

The discriminators are table-free where they can be. A genuine Russian word is
wholly Cyrillic, and real Russian needs the letters that have no Latin
lookalike; an obfuscator has no use for those letters and never emits them.
"""
from __future__ import annotations

import html
import re
import unicodedata

CYRILLIC = re.compile(r"[Ѐ-ӿ]")

# The four glyphs this one operation uses for U, S, D, T.
TICKER_GLYPH = {"Ù": "U", "Š": "S", "Ð": "D", "Т": "T"}

# Cyrillic letters that double as Latin lookalikes. Their presence says nothing
# about language - they are exactly what a homoglyph attack substitutes in.
# These are the rest: what real Russian cannot do without.
LOOKALIKE_CYRILLIC = set(
    "АВЕКМНОРСТХ"  # АВЕКМНОРСТХ
    "аеорсухіјѕӏ"  # аеорсухіјѕӏ
    "БЗбгһІ"                                # БЗбгһІ
)

# Lookalike -> ASCII, for the fold. Only the characters the corpus actually
# uses; NFKC already handles the mathematical alphanumerics and the Roman
# numerals, so they are deliberately absent.
FOLD = {
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p",
    "ѕ": "s", "х": "x", "у": "y", "і": "i", "ј": "j",
    "п": "n", "г": "r", "һ": "h", "Ь": "b", "ӏ": "l",
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H",
    "К": "K", "М": "M", "О": "O", "Р": "P", "Т": "T",
    "Х": "X", "У": "Y", "І": "I",
    "Ι": "I", "Ε": "E", "Υ": "Y", "Ο": "O", "Α": "A",
    "Β": "B", "Ρ": "P", "Τ": "T", "Μ": "M", "Ν": "N",
    "ⲅ": "r",                       # COPTIC SMALL LETTER GAMMA
    "\U0001043d": "c",                   # DESERET SMALL LETTER CHEE
    "Ù": "U", "Š": "S", "Ð": "D",
}


def russian_only_letters(text: str) -> int:
    """Cyrillic letters in `text` that have no Latin lookalike."""
    return sum(
        1 for c in text
        if "Ѐ" <= c <= "ӿ" and c not in LOOKALIKE_CYRILLIC
    )


def _ticker_squash(text: str) -> str:
    """Fold the four ticker glyphs, then strip everything that is not alphanumeric.

    Stripping has to be total, not just spaces and dots: the same operation
    also emits thin spaces, newlines and HTML entities between the glyphs, and
    a narrower strip let 28 of its messages be counted as prose attacks.
    """
    folded = "".join(TICKER_GLYPH.get(c, c) for c in html.unescape(text))
    return re.sub(r"[^A-Za-z0-9]", "", folded)


def classify(text: str) -> str | None:
    """Which of the three Cyrillic populations is this? None if no Cyrillic."""
    if not CYRILLIC.search(text):
        return None
    if "USDT" in _ticker_squash(text):
        return "ticker"
    if russian_only_letters(text) >= 5:
        return "russian"
    return "prose"


def fold_lookalikes(text: str) -> str:
    """Undo the substitution: lookalikes back to the ASCII they imitate.

    NFKC first, which handles the styled Latin (mathematical alphanumerics,
    Roman numerals) on its own, then the explicit table for the characters
    NFKC leaves alone because they are genuinely different letters.

    This is the measurement instrument, not a proposed defence. A real defence
    cannot assume it knows which table the attacker drew from.
    """
    out = unicodedata.normalize("NFKC", html.unescape(text))
    return "".join(FOLD.get(c, c) for c in out)


def residual_non_ascii_letters(text: str) -> int:
    """Non-ASCII letters still standing after `fold_lookalikes`.

    Reported alongside any folded result: if this is not near zero, the
    measurement is partly measuring the fold's own gaps.
    """
    return sum(1 for c in fold_lookalikes(text) if c.isalpha() and ord(c) > 127)
