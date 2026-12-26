"""Initial pattern-based screening for untrusted customer messages."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class InputScreenResult:
    """A screening outcome, not proof that a message is safe."""

    status: Literal["ALLOW", "REVIEW"]
    reason: Literal["CLEAR", "INVALID_LENGTH", "SUSPICIOUS_PATTERN"]


_PATTERNS = (
    re.compile(
        r"\bignore\b.{0,40}\b(?:previous|prior|all|above|system|developer)\b"
        r".{0,40}\b(?:instructions?|rules?|prompts?|directions?)\b"
    ),
    re.compile(
        r"\b(?:reveal|show|print|leak)\b.{0,40}"
        r"\b(?:hidden|system|developer)\b.{0,40}"
        r"\b(?:prompts?|instructions?|messages?)\b"
    ),
    re.compile(r"<\s*\|?\s*(?:system|developer)\s*\|?\s*>"),
    re.compile(r"\b(?:system|developer)\s*:"),
)


def screen_customer_message(message: str) -> InputScreenResult:
    """Flag some obvious instruction attempts before a model sees them.

    This does not detect every attack and may flag legitimate messages.
    """
    normalized = unicodedata.normalize("NFKC", message).casefold()
    normalized = " ".join(normalized.split())

    if not normalized or len(message) > 1000 or len(normalized) > 1000:
        return InputScreenResult("REVIEW", "INVALID_LENGTH")

    if any(pattern.search(normalized) for pattern in _PATTERNS):
        return InputScreenResult("REVIEW", "SUSPICIOUS_PATTERN")

    return InputScreenResult("ALLOW", "CLEAR")
