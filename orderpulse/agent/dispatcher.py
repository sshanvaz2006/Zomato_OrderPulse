"""Validated, budgeted dispatch for preliminary agent tools."""

from collections.abc import Awaitable, Callable, Mapping
from types import MappingProxyType

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.tool_schemas import (
    ExecuteResolutionActionArgs,
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    SearchPolicyArgs,
    ToolArguments,
)

ToolHandler = Callable[[ToolArguments], Awaitable[dict[str, object]]]

_TOOL_SCHEMAS: Mapping[str, type[ToolArguments]] = MappingProxyType(
    {
        "predict_order_risk": PredictOrderRiskArgs,
        "search_zomato_policy_rag": SearchPolicyArgs,
        "execute_resolution_action": ExecuteResolutionActionArgs,
        "get_order_timeline": GetOrderTimelineArgs,
    }
)


class UnknownToolError(ValueError):
    """Raised when a requested tool is not on the allowlist."""


class ToolUnavailableError(RuntimeError):
    """Raised when a tool is disabled or has no configured handler."""


class ToolDispatcher:
    """Validate and dispatch tool calls through a shared budget."""

    def __init__(self, handlers: Mapping[str, ToolHandler]) -> None:
        """Register trusted application handlers for known tool names."""
        unknown = set(handlers) - set(_TOOL_SCHEMAS)

        if unknown:
            raise ValueError("Handlers include an unknown tool")

        self._handlers = dict(handlers)

    async def call(
        self,
        name: str,
        arguments: dict[str, object],
        budget: ToolBudget,
    ) -> dict[str, object]:
        """Count, validate and dispatch one attempted tool call."""
        # Invalid, unavailable and retried calls also consume the budget.
        budget.claim()

        schema = _TOOL_SCHEMAS.get(name)

        if schema is None:
            raise UnknownToolError("Requested tool is not allowed")

        validated = schema.model_validate(arguments)

        # No action is enabled until the full policy and execution
        # safeguards have been implemented and verified.
        if name == "execute_resolution_action":
            raise ToolUnavailableError("Resolution actions are disabled")

        handler = self._handlers.get(name)

        if handler is None:
            raise ToolUnavailableError("Requested tool is not configured")

        return await handler(validated)
