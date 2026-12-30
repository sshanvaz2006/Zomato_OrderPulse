"""Basic contact masking for customer messages sent through the model loop."""

import re

_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9_-])"
)

_INDIAN_MOBILE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:\+91[ -]?)?"
    r"[6-9][0-9]{4}[ -]?[0-9]{5}"
    r"(?![A-Za-z0-9])"
)


def mask_customer_contact(message: str) -> str:
    """Mask common email and Indian mobile formats; not comprehensive PII removal."""
    masked = _EMAIL.sub("[EMAIL REDACTED]", message)
    return _INDIAN_MOBILE.sub("[PHONE REDACTED]", masked)
