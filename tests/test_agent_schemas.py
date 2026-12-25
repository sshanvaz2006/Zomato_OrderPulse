"""Tests for the preliminary resolution-decision schema."""

import pytest
from pydantic import ValidationError

from orderpulse.agent.schemas import ResolutionDecision


def sample_decision() -> dict[str, object]:
    """Return a fictional, structurally valid decision."""
    return {
        "action": "NOTIFY",
        "credit_inr": 0,
        "policy_clauses": ["DEMO-1.1"],
        "customer_message": "We are checking your order and will update you.",
        "language": "en",
        "reasoning_summary": "Fictional test decision.",
    }


def test_accepts_valid_decision() -> None:
    decision = ResolutionDecision.model_validate(sample_decision())

    assert decision.action == "NOTIFY"
    assert decision.policy_clauses == ["DEMO-1.1"]


def test_rejects_credit_above_hard_limit() -> None:
    data = sample_decision()
    data["credit_inr"] = 501

    with pytest.raises(ValidationError):
        ResolutionDecision.model_validate(data)


def test_rejects_negative_credit() -> None:
    data = sample_decision()
    data["credit_inr"] = -1

    with pytest.raises(ValidationError):
        ResolutionDecision.model_validate(data)


def test_rejects_invalid_clause_id() -> None:
    data = sample_decision()
    data["policy_clauses"] = ["not-a-valid-id"]

    with pytest.raises(ValidationError):
        ResolutionDecision.model_validate(data)


def test_rejects_missing_citations() -> None:
    data = sample_decision()
    data["policy_clauses"] = []

    with pytest.raises(ValidationError):
        ResolutionDecision.model_validate(data)


def test_rejects_extra_fields() -> None:
    data = sample_decision()
    data["unexpected"] = "not allowed"

    with pytest.raises(ValidationError):
        ResolutionDecision.model_validate(data)
