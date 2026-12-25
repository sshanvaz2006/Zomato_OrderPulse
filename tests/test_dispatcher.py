"""Tests for validated and budgeted tool dispatch."""

import pytest
from pydantic import ValidationError

from orderpulse.agent.budget import ToolBudget, ToolCallLimitExceeded
from orderpulse.agent.dispatcher import (
    ToolDispatcher,
    ToolUnavailableError,
    UnknownToolError,
)
from orderpulse.agent.tool_schemas import PredictOrderRiskArgs, ToolArguments

ORDER_ID = "ZMT-BLR-20240712-884213"


@pytest.mark.asyncio
async def test_dispatches_valid_tool_to_injected_handler() -> None:
    async def fake_handler(args: ToolArguments) -> dict[str, object]:
        assert isinstance(args, PredictOrderRiskArgs)
        return {"status": "fictional test result"}

    dispatcher = ToolDispatcher({"predict_order_risk": fake_handler})
    budget = ToolBudget()

    result = await dispatcher.call(
        "predict_order_risk",
        {"order_id": ORDER_ID},
        budget,
    )

    assert result["status"] == "fictional test result"
    assert budget.used == 1


@pytest.mark.asyncio
async def test_invalid_arguments_consume_budget() -> None:
    dispatcher = ToolDispatcher({})
    budget = ToolBudget()

    with pytest.raises(ValidationError):
        await dispatcher.call("predict_order_risk", {"order_id": "invalid"}, budget)

    assert budget.used == 1


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected_and_counted() -> None:
    dispatcher = ToolDispatcher({})
    budget = ToolBudget()

    with pytest.raises(UnknownToolError):
        await dispatcher.call("unknown_tool", {}, budget)

    assert budget.used == 1


@pytest.mark.asyncio
async def test_unconfigured_tool_is_rejected() -> None:
    dispatcher = ToolDispatcher({})
    budget = ToolBudget()

    with pytest.raises(ToolUnavailableError):
        await dispatcher.call(
            "predict_order_risk",
            {"order_id": ORDER_ID},
            budget,
        )

    assert budget.used == 1


@pytest.mark.asyncio
async def test_resolution_action_remains_disabled() -> None:
    called = False

    async def fake_handler(args: ToolArguments) -> dict[str, object]:
        nonlocal called
        called = True
        return {"status": "should not run"}

    dispatcher = ToolDispatcher({"execute_resolution_action": fake_handler})
    budget = ToolBudget()

    arguments: dict[str, object] = {
        "order_id": ORDER_ID,
        "action": "ISSUE_CREDIT",
        "credit_inr": 25,
        "message": "Fictional test message",
        "clause_ids": ["DEMO-1.1"],
    }

    with pytest.raises(ToolUnavailableError):
        await dispatcher.call("execute_resolution_action", arguments, budget)

    assert called is False
    assert budget.used == 1


@pytest.mark.asyncio
async def test_seventh_call_is_blocked_before_handler() -> None:
    calls = 0

    async def fake_handler(args: ToolArguments) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"status": "fictional"}

    dispatcher = ToolDispatcher({"predict_order_risk": fake_handler})
    budget = ToolBudget()

    for _ in range(6):
        await dispatcher.call("predict_order_risk", {"order_id": ORDER_ID}, budget)

    with pytest.raises(ToolCallLimitExceeded):
        await dispatcher.call("predict_order_risk", {"order_id": ORDER_ID}, budget)

    assert calls == 6
    assert budget.used == 6


def test_rejects_unknown_handler_registration() -> None:
    async def fake_handler(args: ToolArguments) -> dict[str, object]:
        return {}

    with pytest.raises(ValueError, match="unknown tool"):
        ToolDispatcher({"unknown_tool": fake_handler})
