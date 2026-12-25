"""Tests for preliminary investigation-tool result schemas."""

import pytest
from pydantic import ValidationError

from orderpulse.agent.tool_results import OrderTimeline, RiskPrediction

ORDER_ID = "ZMT-BLR-20240712-884213"


def sample_risk() -> dict[str, object]:
    """Return a fictional risk result."""
    return {
        "order_id": ORDER_ID,
        "predicted_delay_min": 5.0,
        "sla_breach_probability": 0.2,
        "risk_band": "LOW",
        "top_drivers": ["fictional test feature"],
        "model_version": "fictional-test-model",
    }


def sample_timeline() -> dict[str, object]:
    """Return a fictional, chronological timeline."""
    return {
        "order_id": ORDER_ID,
        "order_placed_at": "2024-07-12T20:00:00+05:30",
        "accepted_at": "2024-07-12T20:02:00+05:30",
        "picked_up_at": "2024-07-12T20:15:00+05:30",
    }


def test_accepts_valid_risk_shape() -> None:
    result = RiskPrediction.model_validate(sample_risk())

    assert result.sla_breach_probability == 0.2


def test_rejects_probability_above_one() -> None:
    data = sample_risk()
    data["sla_breach_probability"] = 1.1

    with pytest.raises(ValidationError):
        RiskPrediction.model_validate(data)


def test_rejects_nonfinite_delay() -> None:
    data = sample_risk()
    data["predicted_delay_min"] = float("nan")

    with pytest.raises(ValidationError):
        RiskPrediction.model_validate(data)


def test_rejects_unexpected_risk_field() -> None:
    data = sample_risk()
    data["unexpected"] = "not allowed"

    with pytest.raises(ValidationError):
        RiskPrediction.model_validate(data)


def test_accepts_partial_chronological_timeline() -> None:
    result = OrderTimeline.model_validate(sample_timeline())

    assert result.delivered_at is None


def test_rejects_delivery_before_pickup() -> None:
    data = sample_timeline()
    data["delivered_at"] = "2024-07-12T20:10:00+05:30"

    with pytest.raises(ValidationError):
        OrderTimeline.model_validate(data)


def test_rejects_naive_placement_timestamp() -> None:
    data = sample_timeline()
    data["order_placed_at"] = "2024-07-12T20:00:00"

    with pytest.raises(ValidationError):
        OrderTimeline.model_validate(data)


def test_rejects_blank_model_version() -> None:
    data = sample_risk()
    data["model_version"] = "   "

    with pytest.raises(ValidationError):
        RiskPrediction.model_validate(data)
