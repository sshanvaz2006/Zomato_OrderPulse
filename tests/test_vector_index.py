"""Tests for the FAISS vector index."""

import numpy as np
import pytest

from orderpulse.rag.vector_index import VectorIndex


def test_scores_are_returned_in_insertion_order() -> None:
    index = VectorIndex([[0, 3], [2, 0], [-2, 0]])

    scores = index.score([3, 0])

    np.testing.assert_allclose(scores, [0.0, 1.0, -1.0], atol=1e-6)


def test_rejects_empty_index() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        VectorIndex([])


def test_rejects_zero_index_vector() -> None:
    with pytest.raises(ValueError, match="nonzero"):
        VectorIndex([[0, 0], [1, 0]])


def test_rejects_wrong_query_dimension() -> None:
    index = VectorIndex([[1, 0]])

    with pytest.raises(ValueError, match="matching dimension"):
        index.score([1, 0, 0])


def test_rejects_zero_query() -> None:
    index = VectorIndex([[1, 0]])

    with pytest.raises(ValueError, match="nonzero"):
        index.score([0, 0])
