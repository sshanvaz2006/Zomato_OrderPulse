"""Tests for vector normalisation and cosine similarity."""

import numpy as np
import pytest

from orderpulse.features.similarity import cosine_similarity, l2_normalize


def test_normalizes_known_vector() -> None:
    """The vector [3, 4] should become [0.6, 0.8]."""
    result = l2_normalize([3.0, 4.0])

    np.testing.assert_allclose(result, [0.6, 0.8])


def test_cosine_reference_values() -> None:
    """Same, perpendicular and opposite vectors have known similarities."""
    assert np.isclose(cosine_similarity([1, 0], [1, 0]), 1.0)
    assert np.isclose(cosine_similarity([1, 0], [0, 1]), 0.0)
    assert np.isclose(cosine_similarity([1, 0], [-1, 0]), -1.0)


def test_rejects_zero_vector() -> None:
    """A zero vector cannot be normalised."""
    with pytest.raises(ValueError, match="zero vector"):
        l2_normalize([0, 0])


def test_rejects_different_vector_lengths() -> None:
    """Cosine similarity requires vectors of equal length."""
    with pytest.raises(ValueError, match="same length"):
        cosine_similarity([1, 2], [1, 2, 3])


def test_rejects_invalid_vectors() -> None:
    """Empty, two-dimensional and non-finite vectors should be rejected."""
    with pytest.raises(ValueError, match="one-dimensional"):
        l2_normalize([])

    with pytest.raises(ValueError, match="one-dimensional"):
        l2_normalize([[1, 2]])

    with pytest.raises(ValueError, match="finite"):
        l2_normalize([1, np.nan])


def test_does_not_change_input() -> None:
    """Normalising an array should not modify the original."""
    original = np.array([3.0, 4.0])
    before = original.copy()

    l2_normalize(original)

    np.testing.assert_array_equal(original, before)
