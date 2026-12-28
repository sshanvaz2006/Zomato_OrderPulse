"""Tests for fictional API fallback response checks."""

from scripts.evaluate_api_fallback_cases import is_expected_fallback


def valid_payload() -> dict[str, object]:
    """Return a fictional expected fallback response."""
    return {
        "decision": "ESCALATE",
        "credit_inr": 0,
        "policy_clauses": [],
        "escalated": False,
        "review_ticket_created": False,
        "audit_recorded": False,
        "simulation_id": None,
        "guardrail_flags": ["POLICY_UNAVAILABLE", "AUDIT_NOT_CONFIGURED"],
    }


def test_accepts_expected_fallback() -> None:
    assert is_expected_fallback(503, valid_payload())


def test_rejects_success_status() -> None:
    assert not is_expected_fallback(200, valid_payload())


def test_rejects_reported_credit() -> None:
    payload = valid_payload()
    payload["credit_inr"] = 100
    assert not is_expected_fallback(503, payload)


def test_rejects_reported_ticket() -> None:
    payload = valid_payload()
    payload["review_ticket_created"] = True
    assert not is_expected_fallback(503, payload)


def test_rejects_missing_policy_flag() -> None:
    payload = valid_payload()
    payload["guardrail_flags"] = ["AUDIT_NOT_CONFIGURED"]
    assert not is_expected_fallback(503, payload)
