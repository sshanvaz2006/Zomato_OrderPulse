"""Tests for the fictional offline investigation orchestration."""

import asyncio

from orderpulse.agent.dispatcher import ToolDispatcher
from scripts.demo_integrated_fictional_investigation import (
    ORDER_ID,
    run_investigation,
)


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


def test_fictional_investigation_uses_three_calls_without_action():
    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": risk,
            "get_order_timeline": timeline,
            "search_zomato_policy_rag": policy,
        }
    )
    result = asyncio.run(run_investigation(dispatcher))

    assert result["status"] == "fictional_investigation_complete"
    assert result["tool_calls_used"] == 3
    assert result["policy_verified"] is False
    assert result["action_executed"] is False
    assert result["ticket_created"] is False


def test_missing_investigation_handler_fails_closed():
    dispatcher = ToolDispatcher({"predict_order_risk": risk})
    result = asyncio.run(run_investigation(dispatcher))

    assert result["status"] == "investigation_unavailable"
    assert result["action_executed"] is False
    assert result["ticket_created"] is False


def test_missing_policy_handler_fails_closed():
    dispatcher = ToolDispatcher(
        {"predict_order_risk": risk, "get_order_timeline": timeline}
    )
    result = asyncio.run(run_investigation(dispatcher))

    assert result["status"] == "policy_unavailable"
    assert result["tool_calls_used"] == 3
    assert result["action_executed"] is False


def test_verified_policy_claim_is_not_accepted():
    async def falsely_verified(args):
        return {"policy_verified": True, "chunks": []}

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": risk,
            "get_order_timeline": timeline,
            "search_zomato_policy_rag": falsely_verified,
        }
    )
    result = asyncio.run(run_investigation(dispatcher))

    assert result["status"] == "policy_unavailable"
    assert result["action_executed"] is False
