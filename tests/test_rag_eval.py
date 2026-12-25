"""Tests for retrieval-evaluation metrics."""

import pytest

from orderpulse.evaluation.rag_eval import (
    mean_retrieval_metrics,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_three_finds_relevant_clause() -> None:
    assert recall_at_k(["A", "B", "C"], {"B"}, k=3) == 1.0


def test_recall_excludes_results_after_k() -> None:
    assert recall_at_k(["A", "B", "C", "D"], {"D"}, k=3) == 0.0


def test_recall_with_multiple_relevant_clauses() -> None:
    assert recall_at_k(["A", "B", "C"], {"B", "D"}, k=3) == 0.5


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["A", "B", "C"], {"B"}) == 0.5
    assert reciprocal_rank(["A", "B"], {"C"}) == 0.0


def test_mean_metrics() -> None:
    cases = [
        (["A", "B"], {"B"}),
        (["C", "D"], {"C"}),
    ]

    mean_recall, mrr = mean_retrieval_metrics(cases, k=1)

    assert mean_recall == 0.5
    assert mrr == 0.75


def test_rejects_empty_relevance_set() -> None:
    with pytest.raises(ValueError, match="relevant"):
        recall_at_k(["A"], set())
