"""Tests for preliminary weight-sweep probability conversion."""

import numpy as np
import pytest

from scripts.weight_sweep_preliminary import (
    EXPERIMENTS,
    probabilities_to_logits,
)


def test_required_weight_configurations_are_present() -> None:
    assert len(EXPERIMENTS) == 5
    assert {multiplier for _, multiplier, _ in EXPERIMENTS} == {0.5, 1.0, 2.0}
    assert {weight for _, _, weight in EXPERIMENTS} == {1.0, 5.0, 10.0}


def test_probability_conversion_handles_endpoints() -> None:
    logits = probabilities_to_logits([0.0, 0.5, 1.0])

    assert np.isfinite(logits).all()
    assert logits[0] < logits[1] < logits[2]
    assert logits[1] == pytest.approx(0.0)


@pytest.mark.parametrize("values", [[-0.1, 0.5], [0.5, 1.1], [0.5, np.nan]])
def test_invalid_probabilities_are_rejected(values: list[float]) -> None:
    with pytest.raises(ValueError, match="finite"):
        probabilities_to_logits(values)
