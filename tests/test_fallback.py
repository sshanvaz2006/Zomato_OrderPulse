"""Tests for deterministic agent fallback responses."""

from dataclasses import FrozenInstanceError

import pytest

from orderpulse.agent.fallback import make_fallback


def test_missing_policy_escalates_without_credit() -> None:
    result = make_fallback("POLICY_UNAVAILABLE")

    assert result.action == "ESCALATE"
    assert result.credit_inr == 0
    assert result.reason == "POLICY_UNAVAILABLE"


def test_timeout_escalates_without_credit() -> None:
    result = make_fallback("TIMEOUT")

    assert result.action == "ESCALATE"
    assert result.credit_inr == 0


def test_hinglish_message() -> None:
    result = make_fallback("GUARD_REJECTED", language="hinglish")

    assert result.language == "hinglish"
    assert "human review" in result.customer_message


def test_fallback_result_is_frozen() -> None:
    result = make_fallback("MODEL_UNAVAILABLE")

    with pytest.raises(FrozenInstanceError):
        result.credit_inr = 100
