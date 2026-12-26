"""Optional Azure Prompt Shields adapter.

This module is not connected to the API. Call it only with data the operator
is permitted to send to the configured provider.
"""

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class ShieldResult:
    """A provider screening result, not authorization to take action."""

    status: Literal["NO_DETECTION", "REVIEW", "UNAVAILABLE"]
    reason: str


class _Analysis(BaseModel):
    """Validate one provider analysis."""

    model_config = ConfigDict(strict=True, extra="ignore")

    attack_detected: bool = Field(alias="attackDetected")


class _ShieldResponse(BaseModel):
    """Validate the provider response fields we use."""

    model_config = ConfigDict(strict=True, extra="ignore")

    user_analysis: _Analysis = Field(alias="userPromptAnalysis")
    document_analyses: list[_Analysis] = Field(
        default_factory=list,
        alias="documentsAnalysis",
    )


class AzurePromptShield:
    """Optional hosted screening; the caller owns the HTTP client."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        http_client: httpx.AsyncClient,
        timeout_seconds: float = 3.0,
    ) -> None:
        """Validate trusted application configuration without making a request."""
        if not api_key.strip():
            raise ValueError("An Azure API key is required")

        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")

        if any(character.isspace() for character in endpoint):
            raise ValueError("Invalid Azure endpoint")

        try:
            parsed = urlsplit(endpoint)
            host = parsed.hostname or ""
            port = parsed.port
        except ValueError as exc:
            raise ValueError("Invalid Azure endpoint") from exc

        # This first adapter supports Azure public-cloud resource endpoints.
        valid_host = re.fullmatch(
            r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
            r"\.cognitiveservices\.azure\.com",
            host,
        )

        if (
            parsed.scheme != "https"
            or not valid_host
            or parsed.username is not None
            or parsed.password is not None
            or port not in (None, 443)
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Invalid Azure endpoint")

        self._url = (
            f"https://{host}/contentsafety/text:shieldPrompt"
            "?api-version=2024-09-01"
        )
        self._api_key = api_key.strip()
        self._http_client = http_client
        self._timeout_seconds = timeout_seconds

    async def screen(
        self,
        customer_message: str,
        documents: tuple[str, ...] = (),
    ) -> ShieldResult:
        """Screen untrusted message and document text with the provider.

        UNAVAILABLE must be handled as a safe fallback, not as permission.
        The system prompt must not be included in the submitted documents.
        """
        if (
            not isinstance(customer_message, str)
            or not customer_message.strip()
            or len(customer_message) > 1000
        ):
            return ShieldResult("UNAVAILABLE", "INVALID_MESSAGE")

        if len(documents) > 5 or any(
            not isinstance(document, str)
            or not document.strip()
            or len(document) > 2000
            for document in documents
        ):
            return ShieldResult("UNAVAILABLE", "INVALID_DOCUMENTS")

        try:
            response = await asyncio.wait_for(
                self._http_client.post(
                    self._url,
                    headers={"Ocp-Apim-Subscription-Key": self._api_key},
                    json={
                        "userPrompt": customer_message,
                        "documents": list(documents),
                    },
                    timeout=self._timeout_seconds,
                    follow_redirects=False,
                ),
                timeout=self._timeout_seconds,
            )
            response.raise_for_status()

            if len(response.content) > 100_000:
                return ShieldResult("UNAVAILABLE", "RESPONSE_TOO_LARGE")

            result = _ShieldResponse.model_validate_json(response.content)

            if len(result.document_analyses) != len(documents):
                return ShieldResult("UNAVAILABLE", "INCOMPLETE_RESPONSE")

            if result.user_analysis.attack_detected or any(
                item.attack_detected for item in result.document_analyses
            ):
                return ShieldResult("REVIEW", "POSSIBLE_ATTACK")

            return ShieldResult("NO_DETECTION", "PROVIDER_DID_NOT_FLAG")

        except Exception:  # noqa: BLE001
            # Provider failures must not leak details or permit an action.
            return ShieldResult("UNAVAILABLE", "PROVIDER_ERROR")
