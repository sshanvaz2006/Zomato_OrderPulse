"""Validated decision schema for the preliminary resolution agent."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResolutionDecision(BaseModel):
    """A proposed resolution; validation alone does not authorise action."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(default=0, ge=0, le=500, strict=True)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Literal["en", "hinglish"]
    reasoning_summary: str = Field(max_length=300)

    @field_validator("policy_clauses")
    @classmethod
    def validate_clause_ids(cls, values: list[str]) -> list[str]:
        """Reject clause IDs outside the expected sample format."""
        pattern = r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+(?:\.\d+)*"

        if not all(re.fullmatch(pattern, value) for value in values):
            raise ValueError("Invalid clause ID format")

        return values
