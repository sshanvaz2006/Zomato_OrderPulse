"""Tests for the fictional local-LLM orchestration."""

import asyncio

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.durable_ledger import DurableSimulationLedger
from scripts.demo_integrated_fictional_investigation import ORDER_ID
from scripts.demo_orchestrated_local_llm import orchestrate


async def risk(args):
    return {
        "order_id": ORDER_ID,
        "predicted_delay_min": 1.0,
        "sla_breach_probability": 0.2,
        "risk_band": "LOW",
        "top_drivers": [],
        "model_version": "fictional_test",
    }


async def timeline(args):
    return {
        "order_id": ORDER_ID,
        "order_placed_at": "2022-03-29T19:00:00+05:30",
    }


async def policy(args):
    return {
        "policy_verified": False,
        "chunks": [{"clause_id": "DEMO-02.2", "text": "Fictional clause"}],
    }


def dispatcher():
    return ToolDispatcher(
        {
            "predict_order_risk": risk,
            "get_order_timeline": timeline,
            "search_zomato_policy_rag": policy,
        }
    )


def test_tools_then_model_then_safe_fallback(tmp_path):
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")

    result = asyncio.run(orchestrate(
        dispatcher(),
        ledger,
        lambda payload: {"message": {"content": "Please seek human review."}},
    ))

    assert result["status"] == "fictional_fallback_recorded"
    assert result["tool_calls_used"] == 3
    assert result["tool_selection"] == "application_orchestrated_not_llm_selected"
    assert result["fallback_reason"] == "POLICY_UNAVAILABLE"
    assert result["credit_inr"] == 0
    assert result["action_executed"] is False
    assert result["ticket_created"] is False
    assert len(ledger.entries()) == 1


def test_missing_tool_stops_before_model(tmp_path):
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")
    called = []

    def fake_model(payload):
        called.append(True)
        return {"message": {"content": "unused"}}

    result = asyncio.run(orchestrate(
        ToolDispatcher({"predict_order_risk": risk}),
        ledger,
        fake_model,
    ))

    assert result["status"] == "investigation_unavailable"
    assert result["action_executed"] is False
    assert called == []


def test_model_failure_never_executes_action(tmp_path):
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")

    def unavailable(payload):
        raise OSError("local model unavailable")

    result = asyncio.run(orchestrate(dispatcher(), ledger, unavailable))

    assert result["status"] == "model_unavailable"
    assert result["action_executed"] is False
    assert result["ticket_created"] is False
