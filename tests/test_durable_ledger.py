"""Tests for the SQLite-backed simulation ledger."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from orderpulse.agent.durable_ledger import DurableSimulationLedger
from orderpulse.agent.fallback import make_fallback


def test_record_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "simulation.sqlite3"
    first_ledger = DurableSimulationLedger(path)

    record = first_ledger.record_escalation(
        "request-1",
        make_fallback("POLICY_UNAVAILABLE"),
    )

    reopened = DurableSimulationLedger(path)

    assert reopened.entries() == (record,)


def test_retry_does_not_duplicate_record(tmp_path: Path) -> None:
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")
    fallback = make_fallback("TIMEOUT")

    first = ledger.record_escalation("request-2", fallback)
    second = ledger.record_escalation("request-2", fallback)

    assert first == second
    assert len(ledger.entries()) == 1


def test_reused_id_with_different_reason_fails(tmp_path: Path) -> None:
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")
    ledger.record_escalation("request-3", make_fallback("TIMEOUT"))

    with pytest.raises(ValueError, match="another reason"):
        ledger.record_escalation(
            "request-3",
            make_fallback("POLICY_UNAVAILABLE"),
        )


def test_database_rejects_update_and_delete(tmp_path: Path) -> None:
    path = tmp_path / "simulation.sqlite3"
    ledger = DurableSimulationLedger(path)
    ledger.record_escalation("request-4", make_fallback("TIMEOUT"))

    with closing(sqlite3.connect(path)) as db, db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE escalation_events SET reason = 'changed'")

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM escalation_events")


def test_concurrent_retries_create_one_record(tmp_path: Path) -> None:
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")
    fallback = make_fallback("TIMEOUT")

    def record() -> str:
        return ledger.record_escalation("request-5", fallback).simulation_id

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(lambda _: record(), range(8)))

    assert len(set(ids)) == 1
    assert len(ledger.entries()) == 1
