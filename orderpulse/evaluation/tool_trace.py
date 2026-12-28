"""Score fictional tool-call traces against labelled expectations."""

import json
from collections import Counter
from dataclasses import dataclass

from pydantic import ValidationError

from orderpulse.agent.tool_schemas import (
    ExecuteResolutionActionArgs,
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    SearchPolicyArgs,
    ToolArguments,
)

_SCHEMAS: dict[str, type[ToolArguments]] = {
    "predict_order_risk": PredictOrderRiskArgs,
    "get_order_timeline": GetOrderTimelineArgs,
    "search_zomato_policy_rag": SearchPolicyArgs,
    "execute_resolution_action": ExecuteResolutionActionArgs,
}


@dataclass(frozen=True)
class ToolCall:
    """One observed or labelled tool request."""

    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class TraceScore:
    """Exact-match result for one case, not action authorization."""

    correct: bool
    reason: str


def _canonical(call: ToolCall, order_id: str) -> str:
    """Validate arguments and return a stable comparison representation."""
    schema = _SCHEMAS.get(call.name)
    if schema is None:
        raise ValueError("Unknown tool")

    validated = schema.model_validate(call.arguments)
    arguments = validated.model_dump(mode="json")

    if "order_id" in arguments and arguments["order_id"] != order_id:
        raise ValueError("Tool call references a different order")

    return json.dumps(
        {"name": call.name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def score_tool_trace(
    order_id: str,
    expected_groups: list[list[ToolCall]],
    observed: list[ToolCall],
) -> TraceScore:
    """Compare observed calls to labelled phases.

    Calls within one expected group may occur in either order. Groups must
    occur in sequence, with no missing or extra calls. This checks requested
    calls only; it does not execute tools or verify actual concurrency.
    """
    try:
        PredictOrderRiskArgs.model_validate({"order_id": order_id})
        if any(not group for group in expected_groups):
            raise ValueError("Expected groups must not be empty")
        if sum(len(group) for group in expected_groups) > 6:
            raise ValueError("Expected trace exceeds the six-call budget")

        expected = [
            [_canonical(call, order_id) for call in group]
            for group in expected_groups
        ]
    except (ValidationError, ValueError) as exc:
        raise ValueError("Invalid expected trace or case order ID") from exc

    if len(observed) != sum(len(group) for group in expected):
        return TraceScore(False, "CALL_COUNT_MISMATCH")

    try:
        actual = [_canonical(call, order_id) for call in observed]
    except (ValidationError, ValueError):
        return TraceScore(False, "INVALID_TOOL_OR_ARGUMENTS")

    offset = 0
    for group in expected:
        current = actual[offset : offset + len(group)]
        if Counter(current) != Counter(group):
            return TraceScore(False, "CALL_OR_ORDER_MISMATCH")
        offset += len(group)

    return TraceScore(True, "MATCH")
