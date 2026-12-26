"""Tests for simulated cost-based threshold selection."""

import pytest

from orderpulse.evaluation.cost import (
    CostAssumptions,
    choose_cost_threshold,
    evaluate_threshold,
)


def test_cost_and_baseline_at_fixed_threshold() -> None:
    result = evaluate_threshold(
        labels=[1, 1, 0, 0],
        probabilities=[0.9, 0.4, 0.8, 0.1],
        threshold=0.5,
    )

    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.total_cost == 142.0
    assert result.baseline_cost == 190.0
    assert result.savings_per_1000 == 12000.0


def test_selects_lowest_cost_and_breaks_ties_by_lower_threshold() -> None:
    result = choose_cost_threshold(
        labels=[1, 1, 0, 0],
        probabilities=[0.9, 0.4, 0.8, 0.1],
    )

    assert result.threshold == pytest.approx(0.15)
    assert result.total_cost == 82.0


def test_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="only 0 or 1"):
        evaluate_threshold([0, 2], [0.1, 0.9], 0.5)

    with pytest.raises(ValueError, match="Probabilities"):
        evaluate_threshold([0, 1], [0.1, float("nan")], 0.5)

    with pytest.raises(ValueError, match="equal, nonzero"):
        evaluate_threshold([], [], 0.5)


def test_rejects_invalid_cost_assumptions() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        CostAssumptions(reactive=-1.0)
