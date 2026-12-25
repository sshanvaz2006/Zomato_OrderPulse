"""Tests for the BM25 keyword index."""

import numpy as np
import pytest

from orderpulse.rag.bm25_index import KeywordIndex, tokenize


def test_tokenize_handles_case_and_punctuation() -> None:
    assert tokenize("COLD food!") == ["cold", "food"]


def test_tokenize_preserves_hindi_word_marks() -> None:
    assert tokenize("ठंडा खाना") == ["ठंडा", "खाना"]


def test_matching_text_scores_higher() -> None:
    index = KeywordIndex(["apples red", "bananas yellow", "grapes purple"])

    scores = index.score("apples")

    assert len(scores) == 3
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_empty_query_returns_zero_scores() -> None:
    index = KeywordIndex(["apple", "banana", "grape"])

    np.testing.assert_array_equal(index.score("!!!"), [0.0, 0.0, 0.0])


def test_rejects_empty_index_and_text() -> None:
    with pytest.raises(ValueError, match="At least one"):
        KeywordIndex([])

    with pytest.raises(ValueError, match="at least one token"):
        KeywordIndex(["apple", "!!!"])
