"""Tests for fictional local-LLM fixture components."""

import asyncio

import pytest

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolUnavailableError
from orderpulse.agent.tool_results import OrderTimeline, RiskPrediction
from scripts.evaluate_ollama_fixture_sample import FixtureClient, FixtureDispatcher

ORDER_ID = "ZMT-DEMO-20220329-000001"


def test_fictional_risk_and_timeline_match_schemas():
    async def check():
        dispatcher = FixtureDispatcher()
        budget = ToolBudget()
        risk = await dispatcher.call(
            "predict_order_risk", {"order_id": ORDER_ID}, budget
        )
        timeline = await dispatcher.call(
            "get_order_timeline", {"order_id": ORDER_ID}, budget
        )
        return risk, timeline, budget.used

    risk, timeline, used = asyncio.run(check())

    assert RiskPrediction.model_validate(risk).order_id == ORDER_ID
    assert OrderTimeline.model_validate(timeline).order_id == ORDER_ID
    assert used == 2


def test_fictional_policy_never_becomes_verified():
    async def check():
        dispatcher = FixtureDispatcher()
        return await dispatcher.call(
            "search_zomato_policy_rag",
            {"query": "fictional query", "is_gold": True},
            ToolBudget(),
        )

    result = asyncio.run(check())

    assert result["policy_verified"] is False


def test_action_remains_disabled():
    async def check():
        dispatcher = FixtureDispatcher()
        await dispatcher.call(
            "execute_resolution_action",
            {
                "order_id": ORDER_ID,
                "action": "ISSUE_CREDIT",
                "credit_inr": 10,
                "message": "fictional",
                "clause_ids": ["DEMO-02.2"],
            },
            ToolBudget(),
        )

    with pytest.raises(ToolUnavailableError):
        asyncio.run(check())


def test_fictional_membership_is_passed_to_model(monkeypatch):
    captured = []

    def fake_request(payload):
        captured.append(payload)
        return {
            "message": {
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_order_timeline",
                            "arguments": {"order_id": ORDER_ID},
                        }
                    }
                ]
            }
        }

    monkeypatch.setattr(
        "scripts.demo_ollama_tool_loop.request_ollama", fake_request
    )

    client = FixtureClient(is_gold=True)
    step = asyncio.run(client.next_step(ORDER_ID, "Fictional message", ()))

    assert step.tool_name == "get_order_timeline"
    assert "Fictional test-fixture membership: Gold" in str(captured[0])
