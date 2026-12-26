"""Simulated cost-based threshold evaluation."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostAssumptions:
    """Illustrative PRD working values, not verified business costs."""

    reactive: float = 95.0
    proactive: float = 35.0
    false_alarm: float = 12.0

    def __post_init__(self) -> None:
        for value in (self.reactive, self.proactive, self.false_alarm):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Costs must be finite and non-negative")


@dataclass(frozen=True)
class ThresholdCost:
    """Simulated outcome for one threshold."""

    threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    total_cost: float
    baseline_cost: float
    savings_per_1000: float


def evaluate_threshold(
    labels: Sequence[int],
    probabilities: Sequence[float],
    threshold: float,
    costs: CostAssumptions | None = None,
) -> ThresholdCost:
    """Calculate simulated costs for one threshold.

    Baseline assumes every actual breach is handled reactively.
    A probability equal to the threshold is classified as positive.
    """
    if costs is None:
        costs = CostAssumptions()

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and between 0 and 1")

    actual = np.asarray(labels)
    scores = np.asarray(probabilities, dtype=np.float64)

    if actual.ndim != 1 or scores.ndim != 1:
        raise ValueError("Labels and probabilities must be one-dimensional")

    if len(actual) == 0 or len(actual) != len(scores):
        raise ValueError("Labels and probabilities need equal, nonzero length")

    if not np.isin(actual, [0, 1]).all():
        raise ValueError("Labels must contain only 0 or 1")

    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite and between 0 and 1")

    predicted = scores >= threshold
    positive = actual == 1

    true_positives = int(np.sum(predicted & positive))
    false_positives = int(np.sum(predicted & ~positive))
    false_negatives = int(np.sum(~predicted & positive))

    total_cost = (
        false_negatives * costs.reactive
        + false_positives * costs.false_alarm
        + true_positives * costs.proactive
    )
    baseline_cost = int(np.sum(positive)) * costs.reactive

    return ThresholdCost(
        threshold=threshold,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        total_cost=total_cost,
        baseline_cost=baseline_cost,
        savings_per_1000=(baseline_cost - total_cost) * 1000 / len(actual),
    )


def choose_cost_threshold(
    labels: Sequence[int],
    probabilities: Sequence[float],
    costs: CostAssumptions | None = None,
) -> ThresholdCost:
    """Choose the lowest-cost threshold from 0.05 to 0.95 in steps of 0.05.

    Ties are resolved in favour of the lower threshold.
    Choose on validation data, not the final test set.
    """
    results = [
        evaluate_threshold(labels, probabilities, index / 20, costs)
        for index in range(1, 20)
    ]

    return min(results, key=lambda result: (result.total_cost, result.threshold))
