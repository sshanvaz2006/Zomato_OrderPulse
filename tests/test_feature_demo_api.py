"""Tests for fictional feature-based inference."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def sample_features():
    return {
        "distance_km": 4.0,
        "promised_eta_min": 35.0,
        "order_hour": 19,
        "day_of_week": 1,
        "kitchen_load_30m": 1.0,
        "zone_order_count_60m": 4.0,
        "restaurant_key": "fictional_restaurant",
        "zone_key": "fictional_zone",
    }


def test_feature_demo_success(monkeypatch):
    monkeypatch.setattr(
        "orderpulse.api.feature_demo.score_features",
        lambda features: (3.5, 0.2),
    )
    response = TestClient(app).post(
        "/v1/demo/risk-from-features", json=sample_features()
    )
    assert response.status_code == 200
    assert response.json()["scenario"] == "fictional_supplied_features"
    assert response.json()["breach_score"] == 0.2
    assert "do not use" in response.json()["notice"].lower()


def test_feature_demo_missing_feature():
    features = sample_features()
    del features["promised_eta_min"]
    response = TestClient(app).post(
        "/v1/demo/risk-from-features", json=features
    )
    assert response.status_code == 422


def test_feature_demo_unavailable(monkeypatch):
    def unavailable(features):
        raise FileNotFoundError("artifact missing")

    monkeypatch.setattr(
        "orderpulse.api.feature_demo.score_features", unavailable
    )
    response = TestClient(app).post(
        "/v1/demo/risk-from-features", json=sample_features()
    )
    assert response.status_code == 503


def test_feature_demo_invalid_output(monkeypatch):
    monkeypatch.setattr(
        "orderpulse.api.feature_demo.score_features",
        lambda features: (0.0, float("nan")),
    )
    response = TestClient(app).post(
        "/v1/demo/risk-from-features", json=sample_features()
    )
    assert response.status_code == 503
