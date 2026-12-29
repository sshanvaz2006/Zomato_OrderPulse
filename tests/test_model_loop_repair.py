"""Tests for bounded repair of read-only tool arguments."""

import asyncio

import pytest

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import ModelStep, ToolExchange, run_model_loop
from orderpulse.agent.tool_schemas import PredictOrderRiskArgs, ToolArguments

ORDER_ID = "ZMT-DEMO-20220329-000001"


class FakeClient:
    def __init__(self, steps):
        self.steps = list(steps)
        self.histories = []

    async def next_step(self, order_id, customer_message, history):
        self.histories.append(history)
        return self.steps.pop(0)


def tool(call_id, name, arguments):
    return ModelStep(
        kind="tool",
        call_id=call_id,
        tool_name=name,
        tool_arguments=arguments,
    )


def invalid_policy(call_id="bad"):
    return tool(
        call_id,
        "search_zomato_policy_rag",
        {"order_id": ORDER_ID},
    )


def valid_policy(call_id="fixed"):
    return tool(
        call_id,
        "search_zomato_policy_rag",
        {"query": "fictional delay", "k": 3},
    )


@pytest.mark.asyncio
async def test_invalid_arguments_get_one_counted_repair():
    calls = []

    async def handler(args: ToolArguments) -> dict[str, object]:
        calls.append(args)
        return {"policy_verified": False, "chunks": []}

    client = FakeClient([
        invalid_policy(),
        valid_policy(),
        ModelStep(kind="final", final_text="Fictional proposal"),
    ])

    result = await run_model_loop(
        ORDER_ID,
        "My fictional order is late.",
        client,
        ToolDispatcher({"search_zomato_policy_rag": handler}),
    )

    assert result.status == "PROPOSAL"
    assert result.reason == "UNSCREENED_PROPOSAL"
    assert result.tool_calls == 2
    assert len(calls) == 1
    assert client.histories[1][0].is_error is True
    assert "INVALID_TOOL_ARGUMENTS" in client.histories[1][0].result_json
    assert client.histories[2][-1].is_error is False


@pytest.mark.asyncio
async def test_second_invalid_attempt_stops():
    client = FakeClient([invalid_policy(), invalid_policy("bad-again")])

    result = await run_model_loop(
        ORDER_ID,
        "My fictional order is late.",
        client,
        ToolDispatcher({}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "TOOL_UNAVAILABLE_OR_REJECTED"
    assert result.tool_calls == 2


@pytest.mark.asyncio
async def test_repair_cannot_switch_to_action():
    called = []

    async def action_handler(args: ToolArguments) -> dict[str, object]:
        called.append(True)
        return {"executed": True}

    client = FakeClient([
        invalid_policy(),
        tool("action", "execute_resolution_action", {}),
    ])

    result = await run_model_loop(
        ORDER_ID,
        "My fictional order is late.",
        client,
        ToolDispatcher({"execute_resolution_action": action_handler}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "REPAIR_TOOL_MISMATCH"
    assert result.tool_calls == 2
    assert called == []


@pytest.mark.asyncio
async def test_final_response_cannot_skip_required_repair():
    client = FakeClient([
        invalid_policy(),
        ModelStep(kind="final", final_text="Finished"),
    ])

    result = await run_model_loop(
        ORDER_ID,
        "My fictional order is late.",
        client,
        ToolDispatcher({}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "REPAIR_REQUIRED"
    assert result.tool_calls == 1


@pytest.mark.asyncio
async def test_handler_validation_failure_is_not_retried():
    calls = []

    async def handler(args: ToolArguments) -> dict[str, object]:
        calls.append(True)
        PredictOrderRiskArgs.model_validate({"order_id": "invalid"})
        return {"unused": True}

    client = FakeClient([
        tool("risk", "predict_order_risk", {"order_id": ORDER_ID}),
    ])

    result = await run_model_loop(
        ORDER_ID,
        "My fictional order is late.",
        client,
        ToolDispatcher({"predict_order_risk": handler}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "TOOL_UNAVAILABLE_OR_REJECTED"
    assert result.tool_calls == 1
    assert len(calls) == 1
    assert len(client.histories) == 1


@pytest.mark.asyncio
async def test_repair_cannot_exceed_six_call_budget():
    async def risk_handler(args: ToolArguments) -> dict[str, object]:
        return {"fictional": True}

    steps = [
        tool(f"risk-{index}", "predict_order_risk", {"order_id": ORDER_ID})
        for index in range(5)
    ]
    steps.append(invalid_policy())

    result = await run_model_loop(
        ORDER_ID,
        "My fictional order is late.",
        FakeClient(steps),
        ToolDispatcher({"predict_order_risk": risk_handler}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "TOOL_LIMIT_REACHED"
    assert result.tool_calls == 6


def test_ollama_does_not_count_error_as_completed_tool(monkeypatch):
    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"content": "Finished"}},
    )
    history = (
        ToolExchange("one", "predict_order_risk", "{}", "{}"),
        ToolExchange("two", "get_order_timeline", "{}", "{}"),
        ToolExchange(
            "three",
            "search_zomato_policy_rag",
            "{}",
            '{"error":"INVALID_TOOL_ARGUMENTS"}',
            is_error=True,
        ),
    )
    client = LocalOllamaClient()

    with pytest.raises(ValueError, match="required tools"):
        asyncio.run(client.next_step(ORDER_ID, "Fictional message", history))

    assert client.last_diagnostic == "INCOMPLETE_TOOL_SEQUENCE"
