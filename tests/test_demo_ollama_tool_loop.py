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

def test_invalid_model_step_records_safe_diagnostic(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    call = {"function": {"name": "get_order_timeline", "arguments": {}}}
    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"tool_calls": [call, call]}},
    )

    client = LocalOllamaClient()
    with pytest.raises(ValueError):
        asyncio.run(client.next_step(
            "ZMT-DEMO-20220329-000001", "Fictional message", ()
        ))

    assert client.last_diagnostic == "INVALID_BATCH_ARGUMENTS"


def test_local_connection_failure_records_safe_diagnostic(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    def unavailable(payload):
        raise OSError("local service unavailable")

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        unavailable,
    )

    client = LocalOllamaClient()
    with pytest.raises(OSError):
        asyncio.run(client.next_step(
            "ZMT-DEMO-20220329-000001", "Fictional message", ()
        ))

    assert client.last_diagnostic == "LOCAL_REQUEST_FAILED"

def test_valid_batch_is_dispatched_one_call_at_a_time(monkeypatch):
    import asyncio
    import json

    from orderpulse.agent.model_loop import ToolExchange
    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    order_id = "ZMT-DEMO-20220329-000001"
    calls = [
        {"function": {"name": "predict_order_risk", "arguments": {"order_id": order_id}}},
        {"function": {"name": "get_order_timeline", "arguments": {"order_id": order_id}}},
    ]
    requests = []

    def fake_request(payload):
        requests.append(True)
        return {"message": {"tool_calls": calls}}

    monkeypatch.setattr("scripts.demo_ollama_tool_loop.request_ollama", fake_request)
    client = LocalOllamaClient()

    first = asyncio.run(client.next_step(order_id, "Fictional message", ()))
    history = (
        ToolExchange(
            call_id=first.call_id,
            tool_name=first.tool_name,
            arguments_json=json.dumps(first.tool_arguments),
            result_json="{}",
        ),
    )
    second = asyncio.run(client.next_step(order_id, "Fictional message", history))

    assert first.tool_name == "predict_order_risk"
    assert second.tool_name == "get_order_timeline"
    assert first.call_id != second.call_id
    assert len(requests) == 1


def test_batch_with_action_is_rejected_before_any_dispatch(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    order_id = "ZMT-DEMO-20220329-000001"
    calls = [
        {"function": {"name": "predict_order_risk", "arguments": {"order_id": order_id}}},
        {"function": {"name": "execute_resolution_action", "arguments": {}}},
    ]
    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"tool_calls": calls}},
    )
    client = LocalOllamaClient()

    with pytest.raises(ValueError):
        asyncio.run(client.next_step(order_id, "Fictional message", ()))

    assert client.requested_tools == []
    assert client.last_diagnostic == "UNKNOWN_TOOL_OR_ARGUMENTS"


def test_batch_with_another_order_is_rejected(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    order_id = "ZMT-DEMO-20220329-000001"
    calls = [
        {"function": {"name": "predict_order_risk", "arguments": {"order_id": order_id}}},
        {
            "function": {
                "name": "get_order_timeline",
                "arguments": {"order_id": "ZMT-DEMO-20220329-000002"},
            }
        },
    ]
    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"tool_calls": calls}},
    )
    client = LocalOllamaClient()

    with pytest.raises(ValueError):
        asyncio.run(client.next_step(order_id, "Fictional message", ()))

    assert client.requested_tools == []
    assert client.last_diagnostic == "BATCH_ORDER_MISMATCH"


def test_oversized_batch_is_rejected(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    order_id = "ZMT-DEMO-20220329-000001"
    call = {"function": {"name": "predict_order_risk", "arguments": {"order_id": order_id}}}

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"tool_calls": [call] * 7}},
    )

    client = LocalOllamaClient()
    with pytest.raises(ValueError, match="budget"):
        asyncio.run(client.next_step(order_id, "Fictional message", ()))

    assert client.last_diagnostic == "BATCH_OVER_BUDGET"
    assert client.requested_tools == []


def test_queued_call_requires_matching_history(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    order_id = "ZMT-DEMO-20220329-000001"
    calls = [
        {"function": {"name": "predict_order_risk", "arguments": {"order_id": order_id}}},
        {"function": {"name": "get_order_timeline", "arguments": {"order_id": order_id}}},
    ]

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama",
        lambda payload: {"message": {"tool_calls": calls}},
    )

    client = LocalOllamaClient()
    asyncio.run(client.next_step(order_id, "Fictional message", ()))

    with pytest.raises(ValueError, match="history"):
        asyncio.run(client.next_step(order_id, "Fictional message", ()))

    assert client.last_diagnostic == "BATCH_HISTORY_MISMATCH"

def test_generic_investigation_guidance_is_sent(monkeypatch):
    import asyncio

    from scripts.demo_ollama_tool_loop import LocalOllamaClient

    captured = []
    order_id = "ZMT-DEMO-20220329-000001"

    def fake_request(payload):
        captured.append(payload)
        return {
            "message": {
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_order_timeline",
                            "arguments": {"order_id": order_id},
                        }
                    }
                ]
            }
        }

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama", fake_request
    )

    client = LocalOllamaClient()
    asyncio.run(client.next_step(order_id, "Fictional message", ()))

    system_message = captured[0]["messages"][0]["content"]
    assert "predict_order_risk" in system_message
    assert "get_order_timeline" in system_message
    assert "k=3" in system_message
    assert "not proof of membership" in system_message
