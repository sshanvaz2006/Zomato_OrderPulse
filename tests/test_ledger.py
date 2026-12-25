"""Tests for the in-memory simulated escalation ledger."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from orderpulse.agent.fallback import make_fallback
from orderpulse.agent.ledger import SimulationLedger


def test_records_a_simulated_escalation() -> None:
    ledger = SimulationLedger()

    record = ledger.record_escalation(
        "request-1",
        make_fallback("POLICY_UNAVAILABLE"),
    )

    assert record.simulation_id.startswith("SIM-")
    assert record.reason == "POLICY_UNAVAILABLE"
    assert len(ledger.entries()) == 1


def test_retry_returns_the_same_record() -> None:
    ledger = SimulationLedger()
    fallback = make_fallback("TIMEOUT")

    first = ledger.record_escalation("request-2", fallback)
    second = ledger.record_escalation("request-2", fallback)

    assert first == second
    assert len(ledger.entries()) == 1


def test_reusing_id_for_different_reason_fails() -> None:
    ledger = SimulationLedger()
    ledger.record_escalation("request-3", make_fallback("TIMEOUT"))

    with pytest.raises(ValueError, match="another reason"):
        ledger.record_escalation(
            "request-3",
            make_fallback("POLICY_UNAVAILABLE"),
        )


def test_rejects_invalid_request_id() -> None:
    ledger = SimulationLedger()

    with pytest.raises(ValueError, match="request ID"):
        ledger.record_escalation("../invalid", make_fallback("TIMEOUT"))


def test_concurrent_retries_create_one_record() -> None:
    ledger = SimulationLedger()
    fallback = make_fallback("TIMEOUT")

    def record() -> str:
        return ledger.record_escalation("request-4", fallback).simulation_id

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: record(), range(8)))

    assert len(set(results)) == 1
    assert len(ledger.entries()) == 1
