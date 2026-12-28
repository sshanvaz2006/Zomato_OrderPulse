"""Tests for the offline scripted tool-loop demo."""

import asyncio

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.durable_ledger import DurableSimulationLedger
from scripts.demo_scripted_tool_loop import run_scripted_demo


async def fake_risk(args):
    return {"example": "fictional risk"}


async def fake_timeline(args):
    return {"example": "fictional timeline"}


async def fake_policy(args):
    return {"policy_verified": False, "chunks": []}


def test_scripted_loop_records_safe_fallback(tmp_path):
    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": fake_risk,
            "get_order_timeline": fake_timeline,
            "search_zomato_policy_rag": fake_policy,
        }
    )
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")

    result = asyncio.run(run_scripted_demo(dispatcher, ledger))

    assert result["status"] == "fictional_fallback_recorded"
    assert result["client_type"] == "fixed_script_not_llm"
    assert result["tool_calls"] == 3
    assert result["fallback_reason"] == "POLICY_UNAVAILABLE"
    assert result["credit_inr"] == 0
    assert result["action_executed"] is False
    assert result["ticket_created"] is False
    assert len(ledger.entries()) == 1


def test_scripted_loop_fails_when_tool_missing(tmp_path):
    dispatcher = ToolDispatcher({"predict_order_risk": fake_risk})
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")

    result = asyncio.run(run_scripted_demo(dispatcher, ledger))

    assert result["status"] == "loop_unavailable"
    assert result["action_executed"] is False
    assert result["ticket_created"] is False
    assert ledger.entries() == ()


def test_scripted_loop_rejects_verified_policy_claim(tmp_path):
    async def falsely_verified(args):
        return {"policy_verified": True, "chunks": []}

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": fake_risk,
            "get_order_timeline": fake_timeline,
            "search_zomato_policy_rag": falsely_verified,
        }
    )
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")

    result = asyncio.run(run_scripted_demo(dispatcher, ledger))

    assert result["status"] == "loop_unavailable"
    assert result["action_executed"] is False
    assert ledger.entries() == ()
