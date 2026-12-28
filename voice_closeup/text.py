"""Comparing what should be said with what Whisper heard."""

import difflib
import re
import unicodedata

# Greek writes the same sound in many ways. "τη θέση" and "τι θέσει" must count as equal.
GREEK_SOUNDS = (
    ("αι", "ε"), ("ει", "ι"), ("οι", "ι"), ("υι", "ι"), ("ου", "u"), ("αυ", "αβ"), ("ευ", "εβ"),
    ("η", "ι"), ("υ", "ι"), ("ω", "ο"), ("γγ", "γκ"),
)  # fmt: skip


def plain(text: str) -> str:
    """Lower case, no accents, one kind of sigma."""
    letters = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in letters if unicodedata.category(c) != "Mn").replace("ς", "σ")


def words(text: str) -> list[str]:
    """The words of a text, without punctuation."""
    return re.findall(r"\w+", plain(text))


def sounds(text: str, say_as: dict[str, str] | None = None) -> str:
    """The text as a row of sounds: no spaces, no double letters, English words as they are pronounced."""
    say_as = say_as or {}
    joined = " ".join(plain(say_as.get(w, w)) for w in words(text))
    for spelling, sound in GREEK_SOUNDS:
        joined = joined.replace(spelling, sound)
    return re.sub(r"(.)\1", r"\1", re.sub(r"\W+", "", joined))


def similarity(a: str, b: str) -> float:
    """How alike two texts are, from 0 to 1."""
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def prepare(text: str, language: str, say_as: dict[str, str] | None = None) -> str:
    """The text as the voice should get it."""
    if language == "el":
        text = text.replace(";", "?").replace("\u037e", "?")  # Chatterbox turns ";" into a comma
    for word, spoken in (say_as or {}).items():
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", spoken, text, flags=re.IGNORECASE)
    # "Hello , you ?" -> "Hello, you?". A sign that stands alone makes the voice stumble.
    return re.sub(r"\s+([,.!?;…])", r"\1", " ".join(text.split()))
