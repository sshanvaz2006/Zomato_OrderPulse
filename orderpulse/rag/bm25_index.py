"""Keyword retrieval using BM25."""

import unicodedata

import numpy as np
import numpy.typing as npt
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]


def tokenize(text: str) -> list[str]:
    """Tokenize Unicode letters, marks and numbers after normalisation."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words: list[str] = []
    current: list[str] = []

    for char in normalized:
        if unicodedata.category(char)[0] in {"L", "M", "N"}:
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []

    if current:
        words.append("".join(current))

    return words


class KeywordIndex:
    """A BM25 index built from non-empty texts."""

    def __init__(self, texts: list[str]) -> None:
        """Tokenize and index the supplied texts."""
        if not texts:
            raise ValueError("At least one text is required")

        tokenized = [tokenize(text) for text in texts]

        if any(not tokens for tokens in tokenized):
            raise ValueError("Each text must contain at least one token")

        self._size = len(texts)
        self._index = BM25Okapi(tokenized)

    def score(self, query: str) -> npt.NDArray[np.float64]:
        """Return one keyword score per text, in the original order."""
        tokens = tokenize(query)

        if not tokens:
            return np.zeros(self._size, dtype=np.float64)

        return np.asarray(self._index.get_scores(tokens), dtype=np.float64)
