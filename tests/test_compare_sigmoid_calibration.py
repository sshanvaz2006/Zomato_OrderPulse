"""Tests for preliminary sigmoid-calibration helpers."""

import numpy as np

from scripts.compare_sigmoid_calibration import (
    logit_feature,
    metrics,
    select_f1_threshold,
)


def test_logit_feature_is_finite_at_probability_boundaries() -> None:
    result = logit_feature(np.array([0.0, 0.5, 1.0]))

    assert result.shape == (3, 1)
    assert np.isfinite(result).all()
    assert result[1, 0] == 0.0


def test_threshold_selection_and_metrics() -> None:
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = select_f1_threshold(labels, probabilities)
    result = metrics(labels, probabilities, threshold)

    assert result["f1_at_selected_threshold"] == 1.0
    assert 0.0 <= result["ece"] <= 1.0
    assert result["brier"] >= 0.0
