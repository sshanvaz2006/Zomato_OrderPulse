"""Tests for optional API fallback simulation recording."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orderpulse.agent.durable_ledger import DurableSimulationLedger
from orderpulse.api.main import app


def sample_request() -> dict[str, str]:
    """Return a fictional request."""
    return {
        "order_id": "ZMT-BLR-20240712-884213",
        "customer_id": "CUS-77120934",
        "channel": "chat",
        "message": "Fictional private test message.",
    }


def test_audit_is_off_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ORDERPULSE_SIMULATION_DB", raising=False)

    with TestClient(app) as client:
        response = client.post("/v1/agent/resolve", json=sample_request())

    assert response.status_code == 503
    assert response.json()["audit_recorded"] is False
    assert "AUDIT_NOT_CONFIGURED" in response.json()["guardrail_flags"]


def test_configured_audit_records_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "simulation.sqlite3"
    monkeypatch.setenv("ORDERPULSE_SIMULATION_DB", str(database))

    with TestClient(app) as client:
        response = client.post("/v1/agent/resolve", json=sample_request())

    result = response.json()
    records = DurableSimulationLedger(database).entries()

    assert response.status_code == 503
    assert result["audit_recorded"] is True
    assert result["credit_inr"] == 0
    assert result["review_ticket_created"] is False
    assert len(records) == 1
    assert records[0].simulation_id == result["simulation_id"]
    assert records[0].reason == "POLICY_UNAVAILABLE"
    assert b"Fictional private test message" not in database.read_bytes()


def test_audit_failure_still_returns_safe_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A directory cannot be opened as the SQLite database file.
    monkeypatch.setenv("ORDERPULSE_SIMULATION_DB", str(tmp_path))

    with TestClient(app) as client:
        response = client.post("/v1/agent/resolve", json=sample_request())

    result = response.json()

    assert response.status_code == 503
    assert result["credit_inr"] == 0
    assert result["audit_recorded"] is False
    assert "AUDIT_UNAVAILABLE" in result["guardrail_flags"]


def test_stream_uses_the_same_optional_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "stream.sqlite3"
    monkeypatch.setenv("ORDERPULSE_SIMULATION_DB", str(database))

    with TestClient(app) as client:
        response = client.post("/v1/agent/resolve/stream", json=sample_request())

    data_line = next(line for line in response.text.splitlines() if line.startswith("data: "))
    result = json.loads(data_line.removeprefix("data: "))

    assert response.status_code == 503
    assert result["audit_recorded"] is True
    assert len(DurableSimulationLedger(database).entries()) == 1
