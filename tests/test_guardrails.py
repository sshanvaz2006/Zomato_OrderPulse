"""Tests for initial fail-closed agent checks."""

from orderpulse.agent.guardrails import check_decision
from orderpulse.agent.schemas import ResolutionDecision


def make_decision(
    action: str = "NOTIFY",
    credit: int = 0,
    clauses: list[str] | None = None,
) -> ResolutionDecision:
    """Build a fictional proposed decision for testing."""
    return ResolutionDecision.model_validate(
        {
            "action": action,
            "credit_inr": credit,
            "policy_clauses": clauses if clauses is not None else ["DEMO-1.1"],
            "customer_message": "We are checking your order and will update you.",
            "language": "en",
            "reasoning_summary": "Fictional test decision.",
        }
    )


def test_notification_with_retrieved_citation_passes_initial_checks() -> None:
    result = check_decision(make_decision(), {"DEMO-1.1"})

    assert result.passes_initial_checks


def test_unretrieved_citation_fails() -> None:
    result = check_decision(make_decision(), {"DEMO-2.1"})

    assert not result.passes_initial_checks


def test_non_credit_action_cannot_include_credit() -> None:
    decision = make_decision(action="NOTIFY", credit=25)

    result = check_decision(decision, {"DEMO-1.1"})

    assert not result.passes_initial_checks


def test_credit_is_blocked_without_verified_policy_checks() -> None:
    decision = make_decision(action="ISSUE_CREDIT", credit=25)

    result = check_decision(decision, {"DEMO-1.1"})

    assert not result.passes_initial_checks


def test_empty_citations_are_rechecked() -> None:
    decision = make_decision()

    # Pydantic's frozen setting does not deeply freeze the inner list.
    decision.policy_clauses.clear()

    result = check_decision(decision, {"DEMO-1.1"})

    assert not result.passes_initial_checks
