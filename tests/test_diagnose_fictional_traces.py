"""Tests for fictional trace diagnostics."""

import pytest

from scripts.diagnose_fictional_traces import diagnose

ORDER_ID = "ZMT-SIM-20220301-000001"


def test_valid_recorded_tools_are_counted() -> None:
    inputs = [{"id": "FTC-001", "order_id": ORDER_ID}]
    traces = [
        {
            "id": "FTC-001",
            "calls": [
                {
                    "name": "predict_order_risk",
                    "arguments": {"order_id": ORDER_ID},
                },
                {
                    "name": "get_order_timeline",
                    "arguments": {"order_id": ORDER_ID},
                },
                {
                    "name": "search_zomato_policy_rag",
                    "arguments": {"query": "fictional delay"},
                },
            ],
            "loop_reason": "UNSCREENED_PROPOSAL",
        }
    ]

    report = diagnose(inputs, traces)

    assert report["valid_recorded_calls"] == 3
    assert report["invalid_recorded_calls"] == 0
    assert report["traces_with_all_three_valid_tools_recorded"] == 1


def test_invalid_arguments_and_wrong_order_are_not_counted() -> None:
    inputs = [{"id": "FTC-001", "order_id": ORDER_ID}]
    traces = [
        {
            "id": "FTC-001",
            "calls": [
                {
                    "name": "predict_order_risk",
                    "arguments": {
                        "order_id": "ZMT-SIM-20220301-000002",
                    },
                },
                {
                    "name": "search_zomato_policy_rag",
                    "arguments": {"order_id": ORDER_ID},
                },
            ],
            "loop_reason": "MODEL_UNAVAILABLE",
        }
    ]

    report = diagnose(inputs, traces)

    assert report["valid_recorded_calls"] == 0
    assert report["invalid_recorded_calls"] == 2
    assert report["traces_with_all_three_valid_tools_recorded"] == 0


def test_unknown_trace_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        diagnose(
            [{"id": "FTC-001", "order_id": ORDER_ID}],
            [{"id": "FTC-999", "calls": []}],
        )
