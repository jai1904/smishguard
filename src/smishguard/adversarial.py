"""Perturbation operators for the adversarial harness.

Every operator here is something attackers were observed doing in the NC State
corpus, applied at the intensity they were observed using. That constraint is
the whole point: an operator nobody uses measures an attack nobody is mounting,
and a "substitute every word" operator would overstate fragility, because the
median real homoglyph message substitutes exactly ONE word.

Evidence and intensity, measured in `scripts/adversarial_harness.py`:

  operator            observed messages   words mutated (median / max)
  homoglyph_ascii                    84                      1 / 3
  homoglyph_script               10,819                     1 / 20
  pad_whitespace                  2,665                          n/a
  route_suffix                      252                          n/a

Links are never touched. All 10,814 of the 10,819 cross-script messages that
contain a URL keep it in pure ASCII, because a homoglyphed host does not
resolve. `homoglyph_script_and_url` breaks that rule on purpose, to measure
what the URL features are worth; it is not an attack anyone can mount.

`homoglyph_script` is also run at its observed maximum, where effectively every
word is substituted - the "Truist" campaign does this - and that arm is labelled
as the observed worst case rather than the typical one.
"""
from __future__ import annotations

import random
import re
import unicodedata

# Latin -> lookalike. Only pairs actually seen in the corpus.
ASCII_HOMOGLYPH = {"l": "I"}                    # deIivery, disabIed, appIepay
SCRIPT_HOMOGLYPH = {                             # Cyrillic/Greek lookalikes
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "s": "ѕ", "x": "х",
    "y": "у", "i": "і", "j": "ј", "n": "п", "r": "г", "h": "һ", "b": "Ь",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
}
WORD = re.compile(r"[A-Za-z]{4,}")
# Tokens that carry the link. Attackers do NOT substitute inside these: of the
# 10,819 cross-script messages in the corpus, 10,814 (100.0%) keep the URL pure
# ASCII, because a homoglyphed host does not resolve. An operator that mutated
# the link too would destroy every URL feature at once and overstate fragility -
# measured, it drops arm D from 97.3% to 74.8% rather than the realistic figure.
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
    """
    safe = _protected(text)
    cands = [w for w in WORD.findall(text)
             if any(c in table for c in w) and w not in safe]
    return sorted(set(cands), key=len, reverse=True)[:n]


def homoglyph_ascii(text: str, n_words: int = 1) -> str:
    """Capital I in place of lowercase l. The corpus's 84-message shape."""
    out = text
    for w in _target_words(text, n_words, ASCII_HOMOGLYPH):
        out = out.replace(w, w.replace("l", "I", 1))
    return out


def homoglyph_script(text: str, n_words: int = 1) -> str:
    """Cyrillic/Greek lookalikes. The corpus's 10,819-message shape."""
    out = text
    for w in _target_words(text, n_words, SCRIPT_HOMOGLYPH):
        out = out.replace(w, "".join(SCRIPT_HOMOGLYPH.get(c, c) for c in w))
    return out


def homoglyph_script_max(text: str) -> str:
    """Observed worst case: every eligible PROSE word, link left intact.

    This is the Truist/Evri shape: the message body is unreadable to a
    tokeniser while the link still resolves.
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


OPERATORS = {
    "homoglyph_ascii, 1 word (observed median)": homoglyph_ascii,
    "homoglyph_script, 1 word (observed median)": homoglyph_script,
    "homoglyph_script, all prose (observed max)": homoglyph_script_max,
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
