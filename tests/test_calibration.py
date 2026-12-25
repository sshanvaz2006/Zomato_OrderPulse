"""Tests for the binary calibration metric."""

import pytest

from orderpulse.models.calibration import expected_calibration_error


def test_perfect_predictions_have_zero_error() -> None:
    assert expected_calibration_error([0.0, 1.0], [0, 1]) == 0.0


def test_known_calibration_error() -> None:
    # Both predictions are 0.8; one of the two outcomes is positive.
    result = expected_calibration_error([0.8, 0.8], [1, 0])

    assert result == pytest.approx(0.3)


def test_wrong_extreme_predictions() -> None:
    assert expected_calibration_error([1.0, 0.0], [0, 1]) == 1.0


def test_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError, match="Probabilities"):
        expected_calibration_error([1.2], [1])


def test_rejects_invalid_labels() -> None:
    with pytest.raises(ValueError, match="Labels"):
        expected_calibration_error([0.5], [2])


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="matching lengths"):
        expected_calibration_error([0.2, 0.8], [1])
