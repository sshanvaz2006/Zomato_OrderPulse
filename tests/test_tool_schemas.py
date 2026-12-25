"""Tests for agent tool input schemas."""

import pytest
from pydantic import ValidationError

from orderpulse.agent.tool_schemas import (
    ExecuteResolutionActionArgs,
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    SearchPolicyArgs,
)

ORDER_ID = "ZMT-BLR-20220325-000001"


def test_risk_and_timeline_accept_valid_order_id() -> None:
    assert PredictOrderRiskArgs(order_id=ORDER_ID).order_id == ORDER_ID
    assert GetOrderTimelineArgs(order_id=ORDER_ID).order_id == ORDER_ID


def test_rejects_invalid_order_id() -> None:
    with pytest.raises(ValidationError):
        PredictOrderRiskArgs(order_id="not-an-order-id")


def test_search_defaults() -> None:
    args = SearchPolicyArgs(query="late delivery")

    assert args.k == 5
    assert args.section is None
    assert args.is_gold is False


def test_rejects_blank_query() -> None:
    with pytest.raises(ValidationError):
        SearchPolicyArgs(query="   ")


def test_rejects_search_k_above_limit() -> None:
    with pytest.raises(ValidationError):
        SearchPolicyArgs(query="late delivery", k=11)


def test_rejects_credit_above_hard_limit() -> None:
    with pytest.raises(ValidationError):
        ExecuteResolutionActionArgs(
            order_id=ORDER_ID,
            action="ISSUE_CREDIT",
            credit_inr=501,
            message="Fictional test message",
            clause_ids=["DEMO-1.1"],
        )


def test_rejects_unexpected_arguments() -> None:
    with pytest.raises(ValidationError):
        SearchPolicyArgs.model_validate({"query": "late delivery", "unexpected": "not allowed"})
