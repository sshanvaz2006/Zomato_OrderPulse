"""Tests for preliminary fail-closed decision screening."""

import json

from orderpulse.agent.ledger import SimulationLedger
from orderpulse.agent.workflow import screen_proposal


def proposal(
    action: str = "NOTIFY",
    credit: int = 0,
    clause: str = "DEMO-1.1",
) -> str:
    """Return a fictional model response."""
    return json.dumps(
        {
            "action": action,
            "credit_inr": credit,
            "policy_clauses": [clause],
            "customer_message": "We are checking your order and will update you.",
            "language": "en",
            "reasoning_summary": "Fictional test response.",
        }
    )


def test_missing_policy_uses_fallback() -> None:
    ledger = SimulationLedger()

    result = screen_proposal(
        "req-1",
        proposal(),
        {"DEMO-1.1"},
        policies_verified=False,
        ledger=ledger,
    )

    assert result.status == "FALLBACK"
    assert result.fallback is not None
    assert result.fallback.reason == "POLICY_UNAVAILABLE"
    assert result.fallback.credit_inr == 0
    assert len(ledger.entries()) == 1


def test_missing_model_response_uses_fallback() -> None:
    result = screen_proposal(
        "req-2",
        None,
        {"DEMO-1.1"},
        policies_verified=True,
        ledger=SimulationLedger(),
    )

    assert result.fallback is not None
    assert result.fallback.reason == "MODEL_UNAVAILABLE"


def test_invalid_json_uses_fallback() -> None:
    result = screen_proposal(
        "req-3",
        "not json",
        {"DEMO-1.1"},
        policies_verified=True,
        ledger=SimulationLedger(),
    )

    assert result.fallback is not None
    assert result.fallback.reason == "INVALID_DECISION"


def test_unretrieved_citation_uses_fallback() -> None:
    result = screen_proposal(
        "req-4",
        proposal(clause="DEMO-2.1"),
        {"DEMO-1.1"},
        policies_verified=True,
        ledger=SimulationLedger(),
    )

    assert result.fallback is not None
    assert result.fallback.reason == "GUARD_REJECTED"


def test_credit_proposal_uses_fallback() -> None:
    result = screen_proposal(
        "req-5",
        proposal(action="ISSUE_CREDIT", credit=25),
        {"DEMO-1.1"},
        policies_verified=True,
        ledger=SimulationLedger(),
    )

    assert result.fallback is not None
    assert result.fallback.reason == "GUARD_REJECTED"
    assert result.fallback.credit_inr == 0


def test_valid_notification_is_pending_not_executed() -> None:
    ledger = SimulationLedger()

    result = screen_proposal(
        "req-6",
        proposal(),
        {"DEMO-1.1"},
        policies_verified=True,
        ledger=ledger,
    )

    assert result.status == "PENDING_CHECKS"
    assert result.decision is not None
    assert result.simulation_id is None
    assert len(ledger.entries()) == 0
