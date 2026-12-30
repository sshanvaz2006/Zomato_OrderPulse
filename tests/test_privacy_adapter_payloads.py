"""Offline payload checks for basic model-loop contact masking."""

import json

import httpx
import pytest

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import run_model_loop
from orderpulse.agent.openai_client import OpenAIModelClient
from scripts.demo_ollama_tool_loop import LocalOllamaClient

ORDER_ID = "ZMT-DEMO-20220329-000001"
MESSAGE = "Email demo@example.com or call +91 98765 43210."


def assert_contacts_masked(payload: object) -> None:
    """Check only the fictional contact formats used in this test."""
    text = json.dumps(payload)

    assert "demo@example.com" not in text
    assert "98765 43210" not in text
    assert "[EMAIL REDACTED]" in text
    assert "[PHONE REDACTED]" in text


@pytest.mark.asyncio
async def test_hosted_adapter_receives_masked_message_offline() -> None:
    captured = []

    def fake_provider(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Fictional proposal"}}]},
        )

    transport = httpx.MockTransport(fake_provider)

    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAIModelClient("fake-test-key", "fictional-model", http)
        result = await run_model_loop(
            ORDER_ID,
            MESSAGE,
            client,
            ToolDispatcher({}),
        )

    assert result.reason == "UNSCREENED_PROPOSAL"
    assert len(captured) == 1
    assert_contacts_masked(captured[0])


@pytest.mark.asyncio
async def test_ollama_adapter_receives_masked_message_offline(monkeypatch) -> None:
    captured = []

    def fake_ollama(payload):
        captured.append(payload)
        return {
            "message": {
                "tool_calls": [
                    {
                        "function": {
                            "name": "predict_order_risk",
                            "arguments": {"order_id": ORDER_ID},
                        }
                    }
                ]
            }
        }

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        fake_ollama,
    )

    result = await run_model_loop(
        ORDER_ID,
        MESSAGE,
        LocalOllamaClient(),
        ToolDispatcher({}),
    )

    assert result.status == "UNAVAILABLE"
    assert len(captured) == 1
    assert_contacts_masked(captured[0])
