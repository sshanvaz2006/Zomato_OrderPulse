"""Tests for the fixed fictional investigation API."""

from fastapi.testclient import TestClient

from orderpulse.agent.investigation import InvestigationResult
from orderpulse.api.main import app


def test_fictional_investigation_returns_safe_fallback() -> None:
    with TestClient(app) as client:
        response = client.post("/v1/demo/fictional-investigation")

    assert response.status_code == 200
    body = response.json()
    assert body["scenario"] == "fixed_fictional_example"
    assert body["risk"]["model_version"] == "fictional-fixture-not-calibrated"
    assert body["risk"]["order_id"] == body["timeline"]["order_id"]
    assert body["tool_calls_used"] == 3
    assert body["policy_verified"] is False
    assert body["fallback_reason"] == "POLICY_UNAVAILABLE"
    assert body["fallback_credit_inr"] == 0
    assert body["simulated_record_created"] is True
    assert body["real_ticket_created"] is False
    assert body["real_credit_issued"] is False


def test_demo_failure_returns_unavailable(monkeypatch) -> None:
    async def unavailable(*args, **kwargs):
        return InvestigationResult(
            status="unavailable",
            risk=None,
            timeline=None,
        )

    monkeypatch.setattr(
        "orderpulse.api.investigation_demo.investigate_order",
        unavailable,
    )

    with TestClient(app) as client:
        response = client.post("/v1/demo/fictional-investigation")

    assert response.status_code == 503
    assert response.json()["detail"] == "Fictional investigation is unavailable."


def test_demo_page_links_to_fictional_investigation() -> None:
    with TestClient(app) as client:
        response = client.get("/demo")

    assert response.status_code == 200
    assert "/v1/demo/fictional-investigation" in response.text
