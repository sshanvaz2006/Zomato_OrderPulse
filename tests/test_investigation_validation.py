"""Tests for validation of investigation-tool results."""

import pytest

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.investigation import investigate_order
from orderpulse.agent.tool_schemas import ToolArguments

ORDER_ID = "ZMT-BLR-20240712-884213"


def risk_payload() -> dict[str, object]:
    """Return a fictional risk result."""
    return {
        "order_id": ORDER_ID,
        "predicted_delay_min": 3.0,
        "sla_breach_probability": 0.2,
        "risk_band": "LOW",
        "top_drivers": [],
        "model_version": "fictional-test-model",
    }


def timeline_payload() -> dict[str, object]:
    """Return a fictional timeline."""
    return {
        "order_id": ORDER_ID,
        "order_placed_at": "2024-07-12T20:41:00+05:30",
        "picked_up_at": "2024-07-12T20:50:00+05:30",
    }


def make_dispatcher(
    risk: dict[str, object],
    timeline: dict[str, object],
) -> ToolDispatcher:
    """Create fake handlers for one test."""

    async def risk_handler(args: ToolArguments) -> dict[str, object]:
        return risk

    async def timeline_handler(args: ToolArguments) -> dict[str, object]:
        return timeline

    return ToolDispatcher(
        {
            "predict_order_risk": risk_handler,
            "get_order_timeline": timeline_handler,
        }
    )


@pytest.mark.asyncio
async def test_rejects_invalid_probability() -> None:
    risk = risk_payload()
    risk["sla_breach_probability"] = 1.5

    result = await investigate_order(
        ORDER_ID,
        make_dispatcher(risk, timeline_payload()),
        ToolBudget(),
    )

    assert result.status == "unavailable"
    assert result.risk is None
    assert result.timeline is None


@pytest.mark.asyncio
async def test_rejects_result_for_another_order() -> None:
    timeline = timeline_payload()
    timeline["order_id"] = "ZMT-BLR-20240712-000001"

    result = await investigate_order(
        ORDER_ID,
        make_dispatcher(risk_payload(), timeline),
        ToolBudget(),
    )

    assert result.status == "unavailable"
    assert result.risk is None
    assert result.timeline is None


@pytest.mark.asyncio
async def test_rejects_backwards_timeline() -> None:
    timeline = timeline_payload()
    timeline["delivered_at"] = "2024-07-12T20:45:00+05:30"

    result = await investigate_order(
        ORDER_ID,
        make_dispatcher(risk_payload(), timeline),
        ToolBudget(),
    )

    assert result.status == "unavailable"
    assert result.risk is None
    assert result.timeline is None
