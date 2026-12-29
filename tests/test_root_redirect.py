"""Tests for opening the browser demo from the main address."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def test_root_redirects_to_demo() -> None:
    with TestClient(app) as client:
        response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/demo"


def test_root_opens_demo_when_redirect_is_followed() -> None:
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "Fictional examples only" in response.text
