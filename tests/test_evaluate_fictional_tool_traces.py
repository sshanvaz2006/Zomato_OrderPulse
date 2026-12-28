"""Tests for fictional observed-trace evaluation."""

import pytest

from scripts.evaluate_fictional_tool_traces import score_records

ORDER_ID = "ZMT-SIM-20220301-000001"
RISK = {
    "name": "predict_order_risk",
    "arguments": {"order_id": ORDER_ID},
}


def cases() -> list[dict[str, object]]:
    """Two fictional labels for unit testing."""
    return [
        {"id": "A", "order_id": ORDER_ID, "expected_groups": [[RISK]]},
        {"id": "B", "order_id": ORDER_ID, "expected_groups": [[RISK]]},
    ]


def test_partial_traces_do_not_produce_full_set_accuracy() -> None:
    result = score_records(cases(), [{"id": "A", "calls": [RISK]}])

    assert result["observed_count"] == 1
    assert result["missing_count"] == 1
    assert result["correct_count"] == 1
    assert result["full_set_accuracy"] is None


def test_missing_observations_cannot_produce_accuracy() -> None:
    with pytest.raises(ValueError, match="No observed traces"):
        score_records(cases(), [])


def test_duplicate_observed_ids_are_rejected() -> None:
    observations = [
        {"id": "A", "calls": [RISK]},
        {"id": "A", "calls": [RISK]},
    ]

    with pytest.raises(ValueError, match="unique"):
        score_records(cases(), observations)


def test_unknown_observed_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        score_records(cases(), [{"id": "OTHER", "calls": []}])
