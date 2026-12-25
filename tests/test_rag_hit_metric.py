"""Tests for the PRD-style retrieval hit metric."""

import pytest

from orderpulse.evaluation.rag_eval import hit_at_k, mean_hit_at_k, recall_at_k


def test_hit_differs_from_fractional_recall() -> None:
    retrieved = ["A", "B", "C"]
    relevant = {"B", "D"}

    assert hit_at_k(retrieved, relevant, k=3) == 1.0
    assert recall_at_k(retrieved, relevant, k=3) == 0.5


def test_clause_after_cutoff_is_not_a_hit() -> None:
    assert hit_at_k(["A", "B", "C", "D"], {"D"}, k=3) == 0.0


def test_mean_hit_rate() -> None:
    cases = [
        (["A", "B"], {"B"}),
        (["C", "D"], {"X"}),
    ]

    assert mean_hit_at_k(cases, k=2) == 0.5


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="positive"):
        hit_at_k(["A"], {"A"}, k=0)

    with pytest.raises(ValueError, match="relevant"):
        hit_at_k(["A"], set())

    with pytest.raises(ValueError, match="evaluation case"):
        mean_hit_at_k([])
