"""Tests connecting fallback screening to the durable simulation ledger."""

from pathlib import Path

from orderpulse.agent.durable_ledger import DurableSimulationLedger
from orderpulse.agent.workflow import screen_proposal


def test_missing_policy_fallback_is_saved(tmp_path: Path) -> None:
    path = tmp_path / "simulation.sqlite3"
    ledger = DurableSimulationLedger(path)

    result = screen_proposal(
        request_id="request-1",
        model_response=None,
        retrieved_clause_ids=set(),
        policies_verified=False,
        ledger=ledger,
    )

    assert result.status == "FALLBACK"
    assert result.fallback is not None
    assert result.fallback.credit_inr == 0
    assert result.simulation_id is not None

    reopened = DurableSimulationLedger(path)
    records = reopened.entries()

    assert len(records) == 1
    assert records[0].simulation_id == result.simulation_id
    assert records[0].reason == "POLICY_UNAVAILABLE"


def test_retry_reuses_simulated_record(tmp_path: Path) -> None:
    ledger = DurableSimulationLedger(tmp_path / "simulation.sqlite3")

    first = screen_proposal("request-2", None, set(), policies_verified=False, ledger=ledger)
    second = screen_proposal("request-2", None, set(), policies_verified=False, ledger=ledger)

    assert first.simulation_id == second.simulation_id
    assert len(ledger.entries()) == 1
