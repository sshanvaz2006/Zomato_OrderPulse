"""Deterministic fallback responses for the resolution agent."""

from dataclasses import dataclass
from typing import Literal

FallbackReason = Literal[
    "POLICY_UNAVAILABLE",
    "MODEL_UNAVAILABLE",
    "INVALID_DECISION",
    "GUARD_REJECTED",
    "TIMEOUT",
]

Language = Literal["en", "hinglish"]


@dataclass(frozen=True)
class FallbackResolution:
    """A safe fallback result; it does not itself create a ticket."""

    action: Literal["ESCALATE"]
    credit_inr: Literal[0]
    reason: FallbackReason
    customer_message: str
    language: Language


def make_fallback(
    reason: FallbackReason,
    language: Language = "en",
) -> FallbackResolution:
    """Return a fixed human-review response without issuing credit."""
    valid_reasons = {
        "POLICY_UNAVAILABLE",
        "MODEL_UNAVAILABLE",
        "INVALID_DECISION",
        "GUARD_REJECTED",
        "TIMEOUT",
    }

    if reason not in valid_reasons:
        raise ValueError("Unsupported fallback reason")

    if language == "en":
        message = "A human review is required. This fallback does not issue credit."
    elif language == "hinglish":
        message = (
            "Is request ke liye human review zaroori hai. "
            "Is fallback se koi credit issue nahi hota."
        )
    else:
        raise ValueError("Unsupported language")

    return FallbackResolution(
        action="ESCALATE",
        credit_inr=0,
        reason=reason,
        customer_message=message,
        language=language,
    )
