"""Tests for preliminary sweep metric calculations."""

import numpy as np
import pytest

from scripts.huber_sweep_preliminary import EXPERIMENTS, regression_summary


def test_required_loss_configurations_are_present() -> None:
    assert [delta for _, delta in EXPERIMENTS] == [2.0, 5.0, 8.0, 12.0, None]


def test_regression_summary_calculates_masked_metrics() -> None:
    result = regression_summary(
        np.array([1.0, 3.0, 10.0]),
        np.array([2.0, 1.0, 10.0]),
        np.array([True, True, False]),
    )

    assert result["count"] == 2
    assert result["mae"] == pytest.approx(1.5)
    assert result["rmse"] == pytest.approx(np.sqrt(2.5))


def test_empty_slice_is_reported_as_missing() -> None:
    result = regression_summary([1.0], [2.0], [False])

    assert result == {"count": 0, "mae": None, "rmse": None}


def test_mismatched_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match="align"):
        regression_summary([1.0, 2.0], [1.0], [True, True])
