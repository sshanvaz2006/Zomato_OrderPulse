"""Tests for the beginner-friendly demo result display."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def test_demo_contains_summary_and_technical_details() -> None:
    with TestClient(app) as client:
        response = client.get("/demo")

    assert response.status_code == 200
    assert 'id="summary"' in response.text
    assert "View technical response" in response.text
    assert "Fictional investigation complete" in response.text
    assert "No real credit or support ticket was created" in response.text
