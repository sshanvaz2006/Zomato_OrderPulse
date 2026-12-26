"""Tests for the preliminary provider-neutral model loop."""

import asyncio
import json

import pytest

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import (
    ModelStep,
    ToolExchange,
    run_model_loop,
)
from orderpulse.agent.tool_schemas import ToolArguments

ORDER_ID = "ZMT-BLR-20240712-884213"
OTHER_ORDER_ID = "ZMT-BLR-20240712-884214"


class FakeClient:
    """Return predetermined steps without contacting a model."""

    def __init__(self, steps: list[ModelStep]) -> None:
        self.steps = list(steps)
        self.histories: list[tuple[ToolExchange, ...]] = []

    async def next_step(
        self,
        order_id: str,
        customer_message: str,
        history: tuple[ToolExchange, ...],
    ) -> ModelStep:
        self.histories.append(history)

        if not self.steps:
            raise RuntimeError("No fake step available")

        return self.steps.pop(0)


@pytest.mark.asyncio
async def test_tool_call_then_unscreened_proposal() -> None:
    async def risk_handler(_arguments: ToolArguments) -> dict[str, object]:
        return {"status": "fictional"}

    client = FakeClient(
        [
            ModelStep(
                kind="tool",
                call_id="call-1",
                tool_name="predict_order_risk",
                tool_arguments={"order_id": ORDER_ID},
            ),
            ModelStep(kind="final", final_text="Fictional proposal"),
        ]
    )

    result = await run_model_loop(
        ORDER_ID,
        "My order is late.",
        client,
        ToolDispatcher({"predict_order_risk": risk_handler}),
    )

    assert result.status == "PROPOSAL"
    assert result.proposal == "Fictional proposal"
    assert result.reason == "UNSCREENED_PROPOSAL"
    assert result.tool_calls == 1
    assert len(client.histories[1]) == 1
    assert json.loads(client.histories[1][0].result_json) == {
        "status": "fictional"
    }


@pytest.mark.asyncio
async def test_rejects_a_different_order_id() -> None:
    calls: list[str] = []

    async def risk_handler(_arguments: ToolArguments) -> dict[str, object]:
        calls.append("called")
        return {"status": "fictional"}

    client = FakeClient(
        [
            ModelStep(
                kind="tool",
                call_id="call-1",
                tool_name="predict_order_risk",
                tool_arguments={"order_id": OTHER_ORDER_ID},
            )
        ]
    )

    result = await run_model_loop(
        ORDER_ID,
        "My order is late.",
        client,
        ToolDispatcher({"predict_order_risk": risk_handler}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "ORDER_MISMATCH"
    assert result.tool_calls == 1
    assert calls == []


@pytest.mark.asyncio
async def test_resolution_action_remains_disabled() -> None:
    calls: list[str] = []

    async def action_handler(_arguments: ToolArguments) -> dict[str, object]:
        calls.append("called")
        return {"executed": True}

    client = FakeClient(
        [
            ModelStep(
                kind="tool",
                call_id="call-1",
                tool_name="execute_resolution_action",
                tool_arguments={
                    "order_id": ORDER_ID,
                    "action": "ISSUE_CREDIT",
                    "credit_inr": 100,
                    "message": "Fictional credit",
                    "clause_ids": ["CX-REF-2.3"],
                },
            )
        ]
    )

    result = await run_model_loop(
        ORDER_ID,
        "My order is late.",
        client,
        ToolDispatcher({"execute_resolution_action": action_handler}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.proposal is None
    assert result.tool_calls == 1
    assert calls == []


@pytest.mark.asyncio
async def test_cannot_make_seventh_tool_call() -> None:
    calls: list[str] = []

    async def risk_handler(_arguments: ToolArguments) -> dict[str, object]:
        calls.append("called")
        return {"status": "fictional"}

    steps = [
        ModelStep(
            kind="tool",
            call_id=f"call-{index}",
            tool_name="predict_order_risk",
            tool_arguments={"order_id": ORDER_ID},
        )
        for index in range(7)
    ]

    result = await run_model_loop(
        ORDER_ID,
        "My order is late.",
        FakeClient(steps),
        ToolDispatcher({"predict_order_risk": risk_handler}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.tool_calls == 6
    assert len(calls) == 6


@pytest.mark.asyncio
async def test_model_failure_returns_unavailable() -> None:
    result = await run_model_loop(
        ORDER_ID,
        "My order is late.",
        FakeClient([]),
        ToolDispatcher({}),
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "MODEL_UNAVAILABLE"
    assert result.proposal is None


@pytest.mark.asyncio
async def test_timeout_returns_unavailable() -> None:
    class SlowClient:
        async def next_step(
            self,
            order_id: str,
            customer_message: str,
            history: tuple[ToolExchange, ...],
        ) -> ModelStep:
            await asyncio.sleep(1)
            return ModelStep(kind="final", final_text="Too late")

    result = await run_model_loop(
        ORDER_ID,
        "My order is late.",
        SlowClient(),
        ToolDispatcher({}),
        timeout_seconds=0.01,
    )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "TIMEOUT"
    assert result.proposal is None
