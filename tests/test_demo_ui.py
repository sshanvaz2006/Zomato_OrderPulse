"""Tests for the local browser demonstration."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def test_demo_page_is_available():
    response = TestClient(app).get("/demo")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Fictional examples only" in response.text
    assert "/v1/demo/risk-from-features" in response.text
    assert "/v1/agent/resolve" in response.text


def test_demo_does_not_change_health_route():
    response = TestClient(app).get("/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
