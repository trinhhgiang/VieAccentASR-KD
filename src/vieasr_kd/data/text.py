"""Transcript normalisation shared by training labels and WER scoring.

ViMD transcripts are mixed-case with `, . ?` punctuation. Vietnamese diacritics can be encoded composed (NFC)
or decomposed (NFD); the two render identically but differ byte-wise, which would silently inflate WER, so
everything is folded to NFC first.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

_NON_WORD = re.compile(r"[^\w\s]|_", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def oov_chars(texts: Iterable[str], vocab: Iterable[str]) -> Counter:
    """Characters (excluding spaces) of normalised texts that the tokenizer vocabulary cannot represent."""
    vocab = set(vocab)
    counts: Counter = Counter()
    for t in texts:
        counts.update(c for c in t if c != " " and c not in vocab)
    return counts
