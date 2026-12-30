"""Test the fictional API when its policy tool is unavailable."""

from fastapi.testclient import TestClient

from orderpulse.agent.dispatcher import ToolUnavailableError
from orderpulse.agent.tool_schemas import ToolArguments
from orderpulse.api.main import app


def test_policy_tool_unavailable_returns_503(monkeypatch) -> None:
    async def unavailable_policy(_args: ToolArguments) -> dict[str, object]:
        raise ToolUnavailableError("Internal test detail")

    monkeypatch.setattr(
        "orderpulse.api.investigation_demo.fictional_policy",
        unavailable_policy,
    )

    with TestClient(app) as client:
        response = client.post("/v1/demo/fictional-investigation")

    assert response.status_code == 503
    assert response.json()["detail"] == "Fictional policy tool is unavailable."
    assert "Internal test detail" not in response.text
