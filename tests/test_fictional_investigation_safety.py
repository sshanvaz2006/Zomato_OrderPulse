"""Safety-boundary tests for the fictional investigation endpoint."""

import pytest
from fastapi.testclient import TestClient

from orderpulse.agent.tool_schemas import ToolArguments
from orderpulse.api.main import app


def test_wrong_order_in_risk_result_is_rejected(monkeypatch) -> None:
    async def wrong_order(_args: ToolArguments) -> dict[str, object]:
        return {
            "order_id": "ZMT-DEMO-20220329-000002",
            "predicted_delay_min": 3.0,
            "sla_breach_probability": 0.2,
            "risk_band": "LOW",
            "top_drivers": [],
            "model_version": "fictional-test",
        }

    monkeypatch.setattr(
        "orderpulse.api.investigation_demo.fictional_risk",
        wrong_order,
    )

    with TestClient(app) as client:
        response = client.post("/v1/demo/fictional-investigation")

    assert response.status_code == 503
    assert response.json()["detail"] == "Fictional investigation is unavailable."


@pytest.mark.parametrize(
    "policy",
    [
        {"policy_verified": True, "chunks": []},
        {"policy_verified": False, "chunks": [{"clause_id": "DEMO-1.1"}]},
    ],
)
def test_invalid_policy_fixture_is_rejected(monkeypatch, policy) -> None:
    async def bad_policy(_args: ToolArguments) -> dict[str, object]:
        return policy

    monkeypatch.setattr(
        "orderpulse.api.investigation_demo.fictional_policy",
        bad_policy,
    )

    with TestClient(app) as client:
        response = client.post("/v1/demo/fictional-investigation")

    assert response.status_code == 503
    assert response.json()["detail"] == "Fictional policy fixture is invalid."
