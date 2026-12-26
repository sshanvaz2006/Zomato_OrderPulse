"""Opt-in online screening around the preliminary model loop."""

from typing import Protocol

from orderpulse.agent.azure_prompt_shield import ShieldResult
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import (
    ModelClient,
    ModelLoopResult,
    ModelStep,
    ToolExchange,
    run_model_loop,
)


class OnlineScreen(Protocol):
    """Interface for an optional external input-screening service."""

    async def screen(
        self,
        customer_message: str,
        documents: tuple[str, ...] = (),
    ) -> ShieldResult:
        """Screen untrusted content before a model call."""
        ...


class _ScreeningStopped(RuntimeError):
    """Stop the model loop without exposing provider details."""


class _ScreenedClient:
    """Screen user text and prior tool results before each model call."""

    def __init__(self, client: ModelClient, screen: OnlineScreen) -> None:
        self._client = client
        self._screen = screen
        self.failure_reason: str | None = None

    async def next_step(
        self,
        order_id: str,
        customer_message: str,
        history: tuple[ToolExchange, ...],
    ) -> ModelStep:
        # Tool results are untrusted. Azure accepts at most five documents
        # per request, so screen them in batches without dropping any.
        documents = tuple(exchange.result_json for exchange in history)
        batches = [
            documents[index : index + 5]
            for index in range(0, len(documents), 5)
        ] or [()]

        try:
            for batch in batches:
                result = await self._screen.screen(customer_message, batch)

                if result.status == "REVIEW":
                    self.failure_reason = "ONLINE_SCREEN_REVIEW"
                    raise _ScreeningStopped

                if result.status != "NO_DETECTION":
                    self.failure_reason = "ONLINE_SCREEN_UNAVAILABLE"
                    raise _ScreeningStopped

        except _ScreeningStopped:
            raise
        except Exception as exc:
            self.failure_reason = "ONLINE_SCREEN_UNAVAILABLE"
            raise _ScreeningStopped from exc

        return await self._client.next_step(
            order_id,
            customer_message,
            history,
        )


async def run_online_screened_loop(
    order_id: str,
    customer_message: str,
    client: ModelClient,
    dispatcher: ToolDispatcher,
    screen: OnlineScreen,
    allow_external_transfer: bool = False,
    timeout_seconds: float = 8.0,
) -> ModelLoopResult:
    """Run the preliminary loop with opt-in external screening.

    The transfer flag must come from trusted application configuration,
    not from a customer's request. A returned proposal is still untrusted.
    """
    if allow_external_transfer is not True:
        return ModelLoopResult(
            status="UNAVAILABLE",
            proposal=None,
            reason="EXTERNAL_TRANSFER_NOT_AUTHORIZED",
            tool_calls=0,
        )

    screened_client = _ScreenedClient(client, screen)

    result = await run_model_loop(
        order_id=order_id,
        customer_message=customer_message,
        client=screened_client,
        dispatcher=dispatcher,
        timeout_seconds=timeout_seconds,
    )

    if screened_client.failure_reason is not None:
        return ModelLoopResult(
            status="UNAVAILABLE",
            proposal=None,
            reason=screened_client.failure_reason,
            tool_calls=result.tool_calls,
        )

    return result
