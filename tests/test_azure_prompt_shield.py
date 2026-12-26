"""Offline tests for the optional Azure prompt-screening adapter."""

import asyncio
import json

import httpx
import pytest

from orderpulse.agent.azure_prompt_shield import AzurePromptShield

ENDPOINT = "https://demo-resource.cognitiveservices.azure.com"
FAKE_KEY = "fictional-key-not-real"


@pytest.mark.asyncio
async def test_flags_user_prompt_and_sends_expected_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "userPromptAnalysis": {"attackDetected": True},
                "documentsAnalysis": [],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen("Fictional suspicious message")

    assert result.status == "REVIEW"
    assert result.reason == "POSSIBLE_ATTACK"
    assert len(requests) == 1
    assert requests[0].url.host == "demo-resource.cognitiveservices.azure.com"
    assert requests[0].url.params["api-version"] == "2024-09-01"
    assert requests[0].headers["Ocp-Apim-Subscription-Key"] == FAKE_KEY
    assert json.loads(requests[0].content) == {
        "userPrompt": "Fictional suspicious message",
        "documents": [],
    }


@pytest.mark.asyncio
async def test_flags_an_untrusted_document() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "userPromptAnalysis": {"attackDetected": False},
                "documentsAnalysis": [{"attackDetected": True}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen(
            "My order is late.",
            documents=("Fictional retrieved document",),
        )

    assert result.status == "REVIEW"
    assert result.reason == "POSSIBLE_ATTACK"


@pytest.mark.asyncio
async def test_no_detection_is_not_an_action_authorization() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "userPromptAnalysis": {"attackDetected": False},
                "documentsAnalysis": [],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen("My order is late.")

    assert result.status == "NO_DETECTION"
    assert result.reason == "PROVIDER_DID_NOT_FLAG"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 429, 500])
async def test_provider_http_failure_is_unavailable(status_code: int) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="fictional provider error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen("My order is late.")

    assert result.status == "UNAVAILABLE"
    assert FAKE_KEY not in repr(result)
    assert "fictional provider error" not in repr(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"userPromptAnalysis": {"attackDetected": "false"}},
    ],
)
async def test_rejects_malformed_provider_response(payload: dict[str, object]) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen("My order is late.")

    assert result.status == "UNAVAILABLE"


@pytest.mark.asyncio
async def test_rejects_missing_document_analysis() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "userPromptAnalysis": {"attackDetected": False},
                "documentsAnalysis": [],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen(
            "My order is late.",
            documents=("Fictional retrieved document",),
        )

    assert result.status == "UNAVAILABLE"
    assert result.reason == "INCOMPLETE_RESPONSE"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "http://demo-resource.cognitiveservices.azure.com",
        "https://127.0.0.1",
        "https://demo-resource.cognitiveservices.azure.com.example.org",
        "https://demo-resource.cognitiveservices.azure.com/extra",
        "https://demo-resource.cognitiveservices.azure.com?example=1",
    ],
)
async def test_rejects_unsafe_endpoints(endpoint: str) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200))
    ) as http:
        with pytest.raises(ValueError, match="Invalid Azure endpoint"):
            AzurePromptShield(endpoint, FAKE_KEY, http)


@pytest.mark.asyncio
async def test_invalid_inputs_do_not_make_a_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        empty = await shield.screen(" ")
        too_long = await shield.screen("x" * 1001)
        too_many_documents = await shield.screen(
            "My order is late.",
            documents=("fictional",) * 6,
        )

    assert empty.status == "UNAVAILABLE"
    assert too_long.status == "UNAVAILABLE"
    assert too_many_documents.status == "UNAVAILABLE"
    assert requests == []


@pytest.mark.asyncio
async def test_does_not_follow_redirects() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            302,
            headers={"Location": "https://example.org/redirect"},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen("My order is late.")

    assert result.status == "UNAVAILABLE"
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_timeout_is_unavailable() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http, timeout_seconds=0.01)
        result = await shield.screen("My order is late.")

    assert result.status == "UNAVAILABLE"


@pytest.mark.asyncio
async def test_rejects_oversized_response() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 100_001)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        shield = AzurePromptShield(ENDPOINT, FAKE_KEY, http)
        result = await shield.screen("My order is late.")

    assert result.status == "UNAVAILABLE"
    assert result.reason == "RESPONSE_TOO_LARGE"
