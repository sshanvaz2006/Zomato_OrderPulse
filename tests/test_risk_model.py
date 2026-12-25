"""Tests for the preliminary PyTorch risk model."""

import pytest
import torch

from orderpulse.models.risk_model import RiskModel


def test_model_returns_one_output_per_order() -> None:
    """Both model heads should return one value for each order."""
    model = RiskModel(
        numeric_features=8,
        restaurant_vocab_size=5,
        zone_vocab_size=3,
    )

    numeric = torch.zeros((2, 8))
    restaurant = torch.tensor([0, 4], dtype=torch.long)
    zone = torch.tensor([0, 2], dtype=torch.long)

    delay, sla_logit = model(numeric, restaurant, zone)

    assert delay.shape == (2,)
    assert sla_logit.shape == (2,)
    assert torch.isfinite(delay).all()
    assert torch.isfinite(sla_logit).all()


def test_model_supports_a_single_order() -> None:
    """A batch of one should retain its batch dimension."""
    model = RiskModel(8, 5, 3)

    delay, sla_logit = model(
        torch.zeros((1, 8)),
        torch.tensor([1], dtype=torch.long),
        torch.tensor([1], dtype=torch.long),
    )

    assert delay.shape == (1,)
    assert sla_logit.shape == (1,)


def test_rejects_nonpositive_sizes() -> None:
    """Feature and vocabulary sizes must be positive."""
    with pytest.raises(ValueError, match="must be positive"):
        RiskModel(0, 5, 3)
