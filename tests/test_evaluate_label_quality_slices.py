"""Tests for retrospective label-quality slice summaries."""

import numpy as np
import pytest

from scripts.evaluate_label_quality_slices import summarize_slices


def test_slices_include_all_rows_and_handle_empty_groups() -> None:
    labels = np.array([0, 1, 0])
    probabilities = np.array([0.1, 0.8, 0.2])
    flags = np.array(
        [
            "NO_TIMING_CONFLICT_DETECTED",
            "NO_TIMING_CONFLICT_DETECTED",
            "PICKUP_AFTER_ASSUMED_DELIVERY",
        ]
    )

    result = summarize_slices(labels, probabilities, flags, 0.5)

    assert result["ALL_ROWS"]["rows"] == 3
    assert result["NO_TIMING_CONFLICT_DETECTED"]["breaches"] == 1
    assert result["PICKUP_AFTER_ASSUMED_DELIVERY"]["metrics"] is None
    assert result["UNASSESSED"]["rows"] == 0


def test_mismatched_input_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        summarize_slices(
            np.array([0, 1]),
            np.array([0.1]),
            np.array(["UNASSESSED", "UNASSESSED"]),
            0.5,
        )
