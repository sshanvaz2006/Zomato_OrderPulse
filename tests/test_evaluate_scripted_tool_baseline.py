"""Tests for the fixed scripted-client baseline."""

import asyncio

from scripts.evaluate_scripted_tool_baseline import run_one


def sample(message="My delivery is late. Please check."):
    return {
        "id": "CASE-1",
        "order_id": "ZMT-SIM-20220301-000001",
        "customer_message": message,
        "is_gold_member": False,
    }


def test_records_actual_dispatcher_calls():
    result = asyncio.run(run_one(sample()))

    assert result["loop_status"] == "PROPOSAL"
    assert [call["name"] for call in result["calls"]] == [
        "predict_order_risk",
        "get_order_timeline",
        "search_zomato_policy_rag",
    ]
    assert result["calls"][0]["arguments"]["order_id"] == sample()["order_id"]


def test_invalid_order_does_not_dispatch():
    case = sample()
    case["order_id"] = "not-an-order"

    result = asyncio.run(run_one(case))

    assert result["loop_status"] == "UNAVAILABLE"
    assert result["loop_reason"] == "INVALID_ORDER_ID"
    assert result["calls"] == []
