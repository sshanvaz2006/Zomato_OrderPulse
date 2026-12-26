"""Offline tests for the optional hosted-model adapter."""

import json

import httpx
import pytest

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import ToolExchange, run_model_loop
from orderpulse.agent.openai_client import OpenAIModelClient

ORDER_ID = "ZMT-BLR-20240712-884213"
FAKE_KEY = "test-key-not-real"


def tool_response(name: str, arguments: str) -> dict[str, object]:
    """Build a fictional provider tool-call response."""
    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            },
                        }
                    ],
                }
            }
        ]
    }


@pytest.mark.asyncio
async def test_request_offers_only_read_only_tools() -> None:
    received: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.openai.com"
        assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"

        body = json.loads(request.content.decode("utf-8"))
        received.append(body)

        return httpx.Response(
            200,
            json=tool_response(
                "predict_order_risk",
                json.dumps({"order_id": ORDER_ID}),
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = OpenAIModelClient(FAKE_KEY, "fictional-model", http)
        step = await adapter.next_step(ORDER_ID, "My order is late.", ())

    tool_names = {
        tool["function"]["name"]
        for tool in received[0]["tools"]
    }

    assert tool_names == {
        "predict_order_risk",
        "get_order_timeline",
        "search_zomato_policy_rag",
    }
    assert "execute_resolution_action" not in tool_names
    assert step.kind == "tool"
    assert step.tool_name == "predict_order_risk"
    assert step.tool_arguments == {"order_id": ORDER_ID}


@pytest.mark.asyncio
async def test_replays_tool_history_and_returns_raw_proposal() -> None:
    received: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Fictional proposal"}}]},
        )

    history = (
        ToolExchange(
            call_id="call-1",
            tool_name="predict_order_risk",
            arguments_json=json.dumps({"order_id": ORDER_ID}),
            result_json=json.dumps({"status": "fictional"}),
        ),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = OpenAIModelClient(FAKE_KEY, "fictional-model", http)
        step = await adapter.next_step(ORDER_ID, "My order is late.", history)

    messages = received[0]["messages"]

    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert messages[3]["tool_call_id"] == "call-1"
    assert step.kind == "final"
    assert step.final_text == "Fictional proposal"


@pytest.mark.asyncio
async def test_rejects_an_unavailable_action_tool() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=tool_response("execute_resolution_action", "{}"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = OpenAIModelClient(FAKE_KEY, "fictional-model", http)

        with pytest.raises(ValueError, match="unavailable tool"):
            await adapter.next_step(ORDER_ID, "My order is late.", ())


@pytest.mark.asyncio
async def test_rejects_multiple_tool_calls() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        one = {
            "id": "call-1",
            "type": "function",
            "function": {"name": "predict_order_risk", "arguments": "{}"},
        }
        two = {
            "id": "call-2",
            "type": "function",
            "function": {"name": "get_order_timeline", "arguments": "{}"},
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": None, "tool_calls": [one, two]}}
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = OpenAIModelClient(FAKE_KEY, "fictional-model", http)

        with pytest.raises(ValueError, match="one tool call"):
            await adapter.next_step(ORDER_ID, "My order is late.", ())


@pytest.mark.asyncio
async def test_rejects_malformed_tool_arguments() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=tool_response("predict_order_risk", "not-json"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = OpenAIModelClient(FAKE_KEY, "fictional-model", http)

        with pytest.raises(ValueError):
            await adapter.next_step(ORDER_ID, "My order is late.", ())


@pytest.mark.asyncio
async def test_provider_failure_returns_safe_loop_result() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="fictional provider error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = OpenAIModelClient(FAKE_KEY, "fictional-model", http)

        result = await run_model_loop(
            ORDER_ID,
            "My order is late.",
            adapter,
            ToolDispatcher({}),
        )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "MODEL_UNAVAILABLE"
    assert result.proposal is None
    assert FAKE_KEY not in repr(result)
    assert "fictional provider error" not in repr(result)
