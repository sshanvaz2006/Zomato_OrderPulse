"""Tests for the query-embedding adapter."""

import numpy as np
import pytest

from orderpulse.rag.embedder import SentenceQueryEmbedder


class FakeEncoder:
    """Return a configurable fictional embedding."""

    def __init__(self, output: object) -> None:
        self.output = output

    def encode(
        self,
        text: str,
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> object:
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        return self.output


def test_returns_normalized_vector() -> None:
    embedder = SentenceQueryEmbedder(FakeEncoder([3.0, 4.0]), expected_dimension=2)

    result = embedder.embed_query("fictional query")

    np.testing.assert_allclose(result, [0.6, 0.8])
    assert result.dtype == np.float32


def test_rejects_blank_query() -> None:
    embedder = SentenceQueryEmbedder(FakeEncoder([1.0, 0.0]), expected_dimension=2)

    with pytest.raises(ValueError, match="1 to 300"):
        embedder.embed_query("   ")


def test_rejects_long_query() -> None:
    embedder = SentenceQueryEmbedder(FakeEncoder([1.0, 0.0]), expected_dimension=2)

    with pytest.raises(ValueError, match="1 to 300"):
        embedder.embed_query("x" * 301)


def test_rejects_wrong_dimension() -> None:
    embedder = SentenceQueryEmbedder(FakeEncoder([1.0, 0.0]), expected_dimension=3)

    with pytest.raises(ValueError, match="dimensions"):
        embedder.embed_query("example")


def test_rejects_nonfinite_vector() -> None:
    embedder = SentenceQueryEmbedder(FakeEncoder([np.nan, 1.0]), expected_dimension=2)

    with pytest.raises(ValueError, match="finite"):
        embedder.embed_query("example")


def test_rejects_zero_vector() -> None:
    embedder = SentenceQueryEmbedder(FakeEncoder([0.0, 0.0]), expected_dimension=2)

    with pytest.raises(ValueError, match="nonzero"):
        embedder.embed_query("example")


def test_rejects_invalid_expected_dimension() -> None:
    with pytest.raises(ValueError, match="positive"):
        SentenceQueryEmbedder(FakeEncoder([]), expected_dimension=0)
