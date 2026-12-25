"""Tests for the preliminary risk API endpoint."""

from fastapi.testclient import TestClient

from orderpulse.api.main import app


def sample_request() -> dict[str, object]:
    """Return a fictional request matching the PRD example shape."""
    return {
        "order_id": "ZMT-BLR-20240712-884213",
        "restaurant_id": "RST-BLR-04417",
        "zone_id": "BLR-KORAMANGALA-05",
        "order_placed_at": "2024-07-12T20:41:00+05:30",
        "distance_km": 4.8,
        "weather": "Stormy",
        "traffic_density": "Jam",
        "is_festival": False,
    }


def test_valid_request_fails_safely_without_model() -> None:
    with TestClient(app) as client:
        response = client.post("/v1/risk/score", json=sample_request())

    assert response.status_code == 503
    assert "not available" in response.json()["detail"]


def test_invalid_order_id_is_rejected() -> None:
    request = sample_request()
    request["order_id"] = "invalid"

    with TestClient(app) as client:
        response = client.post("/v1/risk/score", json=request)

    assert response.status_code == 422


def test_unknown_field_is_rejected() -> None:
    request = sample_request()
    request["unexpected"] = "not allowed"

    with TestClient(app) as client:
        response = client.post("/v1/risk/score", json=request)

    assert response.status_code == 422
