"""Tests for the initial API health endpoint."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def test_health_reports_development_limitations() -> None:
    with TestClient(app) as client:
        response = client.get("/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "orderpulse",
        "status": "degraded",
        "risk_model": "not_loaded",
        "policy_index": "not_loaded",
        "resolution_agent": "not_ready",
    }


def test_health_is_documented_in_openapi() -> None:
    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/v1/health" in response.json()["paths"]
