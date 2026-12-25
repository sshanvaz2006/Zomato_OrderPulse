"""Tests for hybrid retrieval scoring."""

import numpy as np
import pytest

from orderpulse.rag.hybrid import hybrid_scores


def test_combines_semantic_and_keyword_scores() -> None:
    result = hybrid_scores([0.2, 0.8], [10.0, 20.0], alpha=0.5)

    np.testing.assert_allclose(result, [0.1, 0.9])


def test_alpha_one_uses_only_cosine_scores() -> None:
    result = hybrid_scores([0.2, 0.8], [10.0, 20.0], alpha=1.0)

    np.testing.assert_allclose(result, [0.2, 0.8])


def test_alpha_zero_uses_normalised_bm25() -> None:
    result = hybrid_scores([0.2, 0.8], [10.0, 20.0], alpha=0.0)

    np.testing.assert_allclose(result, [0.0, 1.0])


def test_equal_bm25_scores_contribute_zero() -> None:
    result = hybrid_scores([0.2, 0.8], [5.0, 5.0], alpha=0.5)

    np.testing.assert_allclose(result, [0.1, 0.4])


def test_empty_scores_return_empty_array() -> None:
    assert hybrid_scores([], []).size == 0


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="matching lengths"):
        hybrid_scores([0.2], [1.0, 2.0])


def test_rejects_invalid_alpha_and_scores() -> None:
    with pytest.raises(ValueError, match="alpha"):
        hybrid_scores([0.2], [1.0], alpha=1.5)

    with pytest.raises(ValueError, match="finite"):
        hybrid_scores([np.nan], [1.0])
