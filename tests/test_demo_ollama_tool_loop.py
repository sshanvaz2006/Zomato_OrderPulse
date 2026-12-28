"""Tests for local Ollama response handling."""

import pytest

from scripts.demo_ollama_tool_loop import parse_message, tool_definitions


def test_parses_one_allowlisted_tool():
    message = {
        "tool_calls": [
            {
                "function": {
                    "name": "get_order_timeline",
                    "arguments": {"order_id": "ZMT-DEMO-20220329-000001"},
                }
            }
        ]
    }

    step = parse_message(message, 1)

    assert step.kind == "tool"
    assert step.tool_name == "get_order_timeline"
    assert step.call_id == "local_1"


def test_rejects_action_tool():
    message = {
        "tool_calls": [
            {"function": {"name": "execute_resolution_action", "arguments": {}}}
        ]
    }

    with pytest.raises(ValueError):
        parse_message(message, 1)


def test_rejects_multiple_calls():
    call = {"function": {"name": "get_order_timeline", "arguments": {}}}

    with pytest.raises(ValueError):
        parse_message({"tool_calls": [call, call]}, 1)


def test_exposes_no_action_tool():
    names = {item["function"]["name"] for item in tool_definitions()}

    assert names == {
        "predict_order_risk",
        "get_order_timeline",
        "search_zomato_policy_rag",
    }
def test_premature_final_is_retried(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    responses = iter([
        {"message": {"content": "I am finished."}},
        {
            "message": {
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_order_timeline",
                            "arguments": {
                                "order_id": "ZMT-DEMO-20220329-000001"
                            },
                        }
                    }
                ]
            }
        },
    ])
    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: next(responses),
    )

    client = LocalOllamaClient()
    step = asyncio.run(client.next_step(
        "ZMT-DEMO-20220329-000001", "Fictional message", ()
    ))

    assert step.tool_name == "get_order_timeline"
    assert client.requested_tools == ["get_order_timeline"]


def test_repeated_premature_final_fails_closed(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"content": "I am finished."}},
    )

    client = LocalOllamaClient()
    with pytest.raises(ValueError, match="required tools"):
        asyncio.run(client.next_step(
            "ZMT-DEMO-20220329-000001", "Fictional message", ()
        ))

    assert client.requested_tools == []
