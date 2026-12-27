"""Text cleaning for Arabic poetry.

Two variants, because the difference between them is the point of the project:

  * `clean` keeps the diacritics (tashkeel). They are the vowel pattern that
    defines a meter - "فَعُولُنْ مَفَاعِيلُنْ" is nothing but consonants plus
    short vowels - so the main model is trained on them.
  * `undiacritized` removes them. Most modern Arabic poetry is written without
    diacritics, so this variant answers the question a reader would actually
    ask: how much of the meter survives when the vowels are gone?

Both variants keep the letters exactly as written (no alef/yaa unification):
unifying them would erase real orthographic information, and unlike a dialect
model there is no spelling noise to normalise away - the corpus is edited text.
"""

import re

_TASHKEEL = re.compile(r"[\u064B-\u0652\u0670\u0653-\u0655]")
_TATWEEL = re.compile(r"\u0640")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_DIGITS = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]+")
# Arabic letters, the diacritics above, and spaces. Everything else goes.
_ALLOWED = re.compile(r"[^\u0621-\u0652\u0670\u0653-\u0655\s*]")
_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Normalised text with diacritics kept."""
    if not isinstance(text, str):
        return ""
    text = _URL.sub(" ", text)
    text = _TATWEEL.sub("", text)
    text = _DIGITS.sub(" ", text)
    text = _ALLOWED.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def undiacritized(text: str) -> str:
    """The same text with the vowel marks removed."""
    return _SPACES.sub(" ", _TASHKEEL.sub("", clean(text))).strip()


def verse(part1: str, part2: str, keep_diacritics: bool = True) -> str:
    """One training example: the two hemistichs joined by a marker.

    The two halves of a line share one meter, and the separator keeps that
    boundary visible to the character n-grams.
    """
    joiner = " * "
    text = f"{part1 or ''}{joiner}{part2 or ''}"
    return clean(text) if keep_diacritics else undiacritized(text)
