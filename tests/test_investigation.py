"""Tests for concurrent preliminary investigation."""

import asyncio

import pytest

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.investigation import investigate_order
from orderpulse.agent.tool_schemas import (
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    ToolArguments,
)

ORDER_ID = "ZMT-BLR-20240712-884213"


def risk_payload() -> dict[str, object]:
    """Return a fictional risk result with the expected shape."""
    return {
        "order_id": ORDER_ID,
        "predicted_delay_min": 3.0,
        "sla_breach_probability": 0.2,
        "risk_band": "LOW",
        "top_drivers": [],
        "model_version": "fictional-test-model",
    }


def timeline_payload() -> dict[str, object]:
    """Return a fictional chronological timeline."""
    return {
        "order_id": ORDER_ID,
        "order_placed_at": "2024-07-12T20:41:00+05:30",
        "picked_up_at": "2024-07-12T20:50:00+05:30",
    }


@pytest.mark.asyncio
async def test_receives_both_fake_tool_results() -> None:
    async def fake_risk(args: ToolArguments) -> dict[str, object]:
        assert isinstance(args, PredictOrderRiskArgs)
        return risk_payload()

    async def fake_timeline(args: ToolArguments) -> dict[str, object]:
        assert isinstance(args, GetOrderTimelineArgs)
        return timeline_payload()

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": fake_risk,
            "get_order_timeline": fake_timeline,
        }
    )
    budget = ToolBudget()

    result = await investigate_order(ORDER_ID, dispatcher, budget)

    assert result.status == "received"
    assert result.risk is not None
    assert result.risk.model_version == "fictional-test-model"
    assert result.timeline is not None
    assert result.timeline.order_id == ORDER_ID
    assert budget.used == 2


@pytest.mark.asyncio
async def test_tools_run_concurrently() -> None:
    risk_started = asyncio.Event()
    timeline_started = asyncio.Event()

    async def fake_risk(args: ToolArguments) -> dict[str, object]:
        risk_started.set()
        await timeline_started.wait()
        return risk_payload()

    async def fake_timeline(args: ToolArguments) -> dict[str, object]:
        timeline_started.set()
        await risk_started.wait()
        return timeline_payload()

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": fake_risk,
            "get_order_timeline": fake_timeline,
        }
    )

    result = await investigate_order(
        ORDER_ID,
        dispatcher,
        ToolBudget(),
        timeout_seconds=1.0,
    )

    assert result.status == "received"


@pytest.mark.asyncio
async def test_timeout_returns_no_partial_results() -> None:
    async def slow_handler(args: ToolArguments) -> dict[str, object]:
        await asyncio.sleep(0.2)
        return {"source": "fictional"}

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": slow_handler,
            "get_order_timeline": slow_handler,
        }
    )
    budget = ToolBudget()

    result = await investigate_order(
        ORDER_ID,
        dispatcher,
        budget,
        timeout_seconds=0.01,
    )

    assert result.status == "timeout"
    assert result.risk is None
    assert result.timeline is None
    assert budget.used == 2


@pytest.mark.asyncio
async def test_handler_failure_returns_no_partial_results() -> None:
    async def failing_handler(args: ToolArguments) -> dict[str, object]:
        raise RuntimeError("fictional failure")

    async def successful_handler(args: ToolArguments) -> dict[str, object]:
        return {"source": "fictional"}

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": failing_handler,
            "get_order_timeline": successful_handler,
        }
    )

    result = await investigate_order(ORDER_ID, dispatcher, ToolBudget())

    assert result.status == "unavailable"
    assert result.risk is None
    assert result.timeline is None


@pytest.mark.asyncio
async def test_unconfigured_tools_return_unavailable() -> None:
    budget = ToolBudget()

    result = await investigate_order(ORDER_ID, ToolDispatcher({}), budget)

    assert result.status == "unavailable"
    assert budget.used == 2


@pytest.mark.asyncio
async def test_rejects_invalid_timeout() -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        await investigate_order(
            ORDER_ID,
            ToolDispatcher({}),
            ToolBudget(),
            timeout_seconds=0.0,
        )
