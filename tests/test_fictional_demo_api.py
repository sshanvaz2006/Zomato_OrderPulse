"""Tests for the fictional model API demonstration."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def test_fictional_demo_returns_labelled_result(monkeypatch):
    """The endpoint exposes only a clearly labelled fabricated result."""
    monkeypatch.setattr(
        "orderpulse.api.fictional_demo.run_fictional_model",
        lambda: (3.5, 0.2),
    )

    response = TestClient(app).get("/v1/demo/fictional-risk")

    assert response.status_code == 200
    body = response.json()
    assert body["scenario"] == "fabricated_example"
    assert body["model_status"] == "preliminary_not_promoted"
    assert body["predicted_delay_min"] == 3.5
    assert body["breach_score"] == 0.2
    assert "do not use" in body["notice"].lower()


def test_fictional_demo_fails_closed(monkeypatch):
    """A missing artifact must not produce a fabricated success."""
    def unavailable():
        raise FileNotFoundError("local artifact missing")

    monkeypatch.setattr(
        "orderpulse.api.fictional_demo.run_fictional_model",
        unavailable,
    )

    response = TestClient(app).get("/v1/demo/fictional-risk")

    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


def test_fictional_demo_rejects_invalid_score(monkeypatch):
    """Invalid model outputs are not returned as successful results."""
    monkeypatch.setattr(
        "orderpulse.api.fictional_demo.run_fictional_model",
        lambda: (1.0, 1.5),
    )

    response = TestClient(app).get("/v1/demo/fictional-risk")

    assert response.status_code == 503
