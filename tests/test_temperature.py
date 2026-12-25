"""Tests for binary temperature scaling."""

import numpy as np
import pytest

from orderpulse.models.temperature import apply_temperature, fit_temperature


def binary_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    """Calculate binary negative log-likelihood from logits."""
    losses = np.logaddexp(0.0, logits) - labels * logits
    return float(np.mean(losses))


def test_fitted_temperature_reduces_calibration_set_nll() -> None:
    logits = np.array([-4.0, -2.0, 1.0, 4.0])
    labels = np.array([0.0, 1.0, 0.0, 1.0])

    temperature = fit_temperature(logits, labels)

    assert temperature > 0
    assert binary_nll(logits / temperature, labels) <= binary_nll(logits, labels)


def test_scaling_preserves_logit_ranking() -> None:
    logits = np.array([-2.0, 0.0, 3.0])

    probabilities = apply_temperature(logits, temperature=2.0)

    assert probabilities[0] < probabilities[1] < probabilities[2]
    assert probabilities[1] == pytest.approx(0.5)


def test_rejects_nonpositive_temperature() -> None:
    with pytest.raises(ValueError, match="positive"):
        apply_temperature([1.0], temperature=0.0)


def test_fitting_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both binary classes"):
        fit_temperature([0.2, 0.4], [0, 0])
