"""Tests connecting the preliminary hybrid-retrieval components."""

import pytest

from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever


def sample_chunks() -> list[PolicyChunk]:
    """Return fictional clauses for offline testing."""
    return [
        PolicyChunk("DEMO-1.1", "fruit", "Apples", "Red apples", None),
        PolicyChunk("DEMO-1.2", "fruit", "Bananas", "Yellow bananas", None),
        PolicyChunk("DEMO-2.1", "colour", "Blue", "Blue paint", None),
    ]


def test_semantic_scores_return_expected_top_chunk() -> None:
    retriever = HybridRetriever(
        sample_chunks(),
        [[1, 0], [0, 1], [-1, 0]],
        alpha=1.0,
    )

    results = retriever.search("example", [1, 0], k=2)

    assert len(results) == 2
    assert results[0].chunk.clause_id == "DEMO-1.1"
    assert results[1].chunk.clause_id == "DEMO-1.2"


def test_keyword_scores_return_expected_top_chunk() -> None:
    retriever = HybridRetriever(
        sample_chunks(),
        [[1, 0], [0, 1], [-1, 0]],
        alpha=0.0,
    )

    results = retriever.search("bananas", [1, 0], k=1)

    assert results[0].chunk.clause_id == "DEMO-1.2"


def test_section_filter() -> None:
    retriever = HybridRetriever(
        sample_chunks(),
        [[1, 0], [0, 1], [-1, 0]],
    )

    results = retriever.search("blue", [1, 0], section="colour")

    assert len(results) == 1
    assert results[0].chunk.clause_id == "DEMO-2.1"


def test_unknown_section_returns_no_results() -> None:
    retriever = HybridRetriever(
        sample_chunks(),
        [[1, 0], [0, 1], [-1, 0]],
    )

    assert retriever.search("example", [1, 0], section="missing") == []


def test_rejects_misaligned_vectors() -> None:
    with pytest.raises(ValueError, match="exactly one vector"):
        HybridRetriever(sample_chunks(), [[1, 0]])


def test_rejects_empty_query() -> None:
    retriever = HybridRetriever(
        sample_chunks(),
        [[1, 0], [0, 1], [-1, 0]],
    )

    with pytest.raises(ValueError, match="empty"):
        retriever.search(" ", [1, 0])
