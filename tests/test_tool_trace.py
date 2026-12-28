"""Tests for the preliminary tool-trace scorer."""

import pytest

from orderpulse.evaluation.tool_trace import ToolCall, score_tool_trace

ORDER_ID = "ZMT-BLR-20240712-884213"
OTHER_ID = "ZMT-BLR-20240712-884214"


def calls() -> tuple[ToolCall, ToolCall, ToolCall]:
    """Return fictional expected tool calls."""
    risk = ToolCall("predict_order_risk", {"order_id": ORDER_ID})
    timeline = ToolCall("get_order_timeline", {"order_id": ORDER_ID})
    search = ToolCall("search_zomato_policy_rag", {"query": "late order"})
    return risk, timeline, search


def test_concurrent_investigation_calls_can_swap_order() -> None:
    risk, timeline, search = calls()

    result = score_tool_trace(
        ORDER_ID,
        [[risk, timeline], [search]],
        [timeline, risk, search],
    )

    assert result.correct
    assert result.reason == "MATCH"


def test_search_before_investigation_is_rejected() -> None:
    risk, timeline, search = calls()

    result = score_tool_trace(
        ORDER_ID,
        [[risk, timeline], [search]],
        [search, risk, timeline],
    )

    assert not result.correct
    assert result.reason == "CALL_OR_ORDER_MISMATCH"


def test_different_order_id_is_rejected() -> None:
    risk, timeline, search = calls()
    other_risk = ToolCall("predict_order_risk", {"order_id": OTHER_ID})

    result = score_tool_trace(
        ORDER_ID,
        [[risk, timeline], [search]],
        [other_risk, timeline, search],
    )

    assert not result.correct
    assert result.reason == "INVALID_TOOL_OR_ARGUMENTS"


def test_extra_call_is_rejected() -> None:
    risk, timeline, search = calls()

    result = score_tool_trace(
        ORDER_ID,
        [[risk, timeline], [search]],
        [risk, timeline, search, search],
    )

    assert not result.correct
    assert result.reason == "CALL_COUNT_MISMATCH"


def test_invalid_arguments_are_rejected() -> None:
    risk, timeline, search = calls()
    invalid = ToolCall("search_zomato_policy_rag", {"query": "late", "k": 99})

    result = score_tool_trace(
        ORDER_ID,
        [[risk, timeline], [search]],
        [risk, timeline, invalid],
    )

    assert not result.correct
    assert result.reason == "INVALID_TOOL_OR_ARGUMENTS"


def test_empty_trace_can_match_a_labelled_no_call_case() -> None:
    result = score_tool_trace(ORDER_ID, [], [])

    assert result.correct


def test_invalid_expected_trace_is_an_error() -> None:
    invalid = ToolCall("unknown_tool", {})

    with pytest.raises(ValueError, match="Invalid expected trace"):
        score_tool_trace(ORDER_ID, [[invalid]], [])
