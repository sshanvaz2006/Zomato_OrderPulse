"""Preliminary provider-neutral tool-calling loop.

This module is not connected to the API. Model proposals and tool results
are untrusted data; a proposal is not an approved decision.
"""

import asyncio
import json
import math
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from orderpulse.agent.budget import ToolBudget, ToolCallLimitExceeded
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.injection_guard import screen_customer_message


@dataclass(frozen=True)
class ToolExchange:
    """One tool call and its result, represented as JSON data."""

    call_id: str
    tool_name: str
    arguments_json: str
    result_json: str


@dataclass(frozen=True)
class ModelStep:
    """One model response: either a tool request or a final proposal."""

    kind: Literal["tool", "final"]
    call_id: str | None = None
    tool_name: str | None = None
    tool_arguments: dict[str, object] | None = None
    final_text: str | None = None


class ModelClient(Protocol):
    """Interface for a trusted provider adapter."""

    async def next_step(
        self,
        order_id: str,
        customer_message: str,
        history: tuple[ToolExchange, ...],
    ) -> ModelStep:
        """Return one model step.

        Customer messages and tool results must be treated as untrusted data.
        """
        ...


@dataclass(frozen=True)
class ModelLoopResult:
    """Loop outcome; a proposal still requires independent screening."""

    status: Literal["PROPOSAL", "UNAVAILABLE"]
    proposal: str | None
    reason: str
    tool_calls: int


async def run_model_loop(
    order_id: str,
    customer_message: str,
    client: ModelClient,
    dispatcher: ToolDispatcher,
    timeout_seconds: float = 8.0,
) -> ModelLoopResult:
    """Run at most six tool calls and return an unscreened proposal.

    No resolution action is approved or executed by this function. Do not
    display a returned proposal to a customer without the remaining checks.
    """
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite")

    budget = ToolBudget(max_calls=6)

    def unavailable(reason: str) -> ModelLoopResult:
        return ModelLoopResult(
            status="UNAVAILABLE",
            proposal=None,
            reason=reason,
            tool_calls=budget.used,
        )

    if re.fullmatch(r"ZMT-[A-Z0-9]+(?:-[A-Z0-9]+)*-\d{8}-\d{6}", order_id) is None:
        return unavailable("INVALID_ORDER_ID")

    if not customer_message.strip() or len(customer_message) > 1000:
        return unavailable("INVALID_MESSAGE")

    if screen_customer_message(customer_message).status != "ALLOW":
        return unavailable("INPUT_REVIEW_REQUIRED")

    async def run() -> ModelLoopResult:
        history: list[ToolExchange] = []
        seen_call_ids: set[str] = set()

        # Six tool requests plus one opportunity for a final response.
        for _ in range(7):
            try:
                step = await client.next_step(
                    order_id,
                    customer_message,
                    tuple(history),
                )
            except Exception:  # noqa: BLE001
                # Do not expose provider errors to the caller.
                return unavailable("MODEL_UNAVAILABLE")

            if not isinstance(step, ModelStep):
                return unavailable("INVALID_MODEL_STEP")

            if step.kind == "final":
                if (
                    step.final_text is None
                    or not step.final_text.strip()
                    or len(step.final_text) > 8192
                    or step.call_id is not None
                    or step.tool_name is not None
                    or step.tool_arguments is not None
                ):
                    return unavailable("INVALID_MODEL_STEP")

                return ModelLoopResult(
                    status="PROPOSAL",
                    proposal=step.final_text,
                    reason="UNSCREENED_PROPOSAL",
                    tool_calls=budget.used,
                )

            if (
                step.kind != "tool"
                or step.final_text is not None
                or step.call_id is None
                or re.fullmatch(r"[A-Za-z0-9_-]{1,80}", step.call_id) is None
                or step.call_id in seen_call_ids
                or step.tool_name is None
                or not isinstance(step.tool_arguments, dict)
            ):
                return unavailable("INVALID_MODEL_STEP")

            seen_call_ids.add(step.call_id)

            # Risk and timeline calls must not switch to another order.
            if (
                step.tool_name in {"predict_order_risk", "get_order_timeline"}
                and step.tool_arguments.get("order_id") != order_id
            ):
                try:
                    budget.claim()
                except ToolCallLimitExceeded:
                    return unavailable("TOOL_LIMIT_REACHED")
                return unavailable("ORDER_MISMATCH")

            try:
                arguments_json = json.dumps(
                    step.tool_arguments,
                    ensure_ascii=False,
                    allow_nan=False,
                )

                if len(arguments_json) > 8192:
                    return unavailable("TOOL_ARGUMENTS_TOO_LARGE")

                result = await dispatcher.call(
                    step.tool_name,
                    step.tool_arguments,
                    budget,
                )

                result_json = json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                )

                if len(result_json) > 8192:
                    return unavailable("TOOL_RESULT_TOO_LARGE")

            except Exception:  # noqa: BLE001
                # Tool failures must not produce a partial proposal.
                return unavailable("TOOL_UNAVAILABLE_OR_REJECTED")

            history.append(
                ToolExchange(
                    call_id=step.call_id,
                    tool_name=step.tool_name,
                    arguments_json=arguments_json,
                    result_json=result_json,
                )
            )

        return unavailable("MODEL_STEP_LIMIT_REACHED")

    try:
        return await asyncio.wait_for(run(), timeout=timeout_seconds)
    except TimeoutError:
        return unavailable("TIMEOUT")
