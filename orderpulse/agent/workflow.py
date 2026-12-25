"""Preliminary fail-closed screening for proposed agent decisions."""

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from orderpulse.agent.fallback import (
    FallbackReason,
    FallbackResolution,
    Language,
    make_fallback,
)
from orderpulse.agent.guardrails import check_decision
from orderpulse.agent.protocols import EscalationRecorder
from orderpulse.agent.schemas import ResolutionDecision


@dataclass(frozen=True)
class ScreeningResult:
    """Screening result; neither status means an action was executed."""

    status: Literal["FALLBACK", "PENDING_CHECKS"]
    decision: ResolutionDecision | None
    fallback: FallbackResolution | None
    simulation_id: str | None


def screen_proposal(
    request_id: str,
    model_response: str | None,
    retrieved_clause_ids: set[str],
    policies_verified: bool,
    ledger: EscalationRecorder,
    language: Language = "en",
) -> ScreeningResult:
    """Screen one proposal without executing any resolution action.

    policies_verified and retrieved_clause_ids must be supplied by trusted
    application code, not by the customer or a model-generated claim.
    """
    if re.fullmatch(r"[A-Za-z0-9._:-]{1,80}", request_id) is None:
        raise ValueError("Invalid request ID")

    def fallback_result(reason: FallbackReason) -> ScreeningResult:
        fallback = make_fallback(reason, language)
        record = ledger.record_escalation(request_id, fallback)

        return ScreeningResult(
            status="FALLBACK",
            decision=None,
            fallback=fallback,
            simulation_id=record.simulation_id,
        )

    if not policies_verified or not retrieved_clause_ids:
        return fallback_result("POLICY_UNAVAILABLE")

    if model_response is None:
        return fallback_result("MODEL_UNAVAILABLE")

    if len(model_response) > 8192:
        return fallback_result("INVALID_DECISION")

    try:
        decision = ResolutionDecision.model_validate_json(model_response)
    except ValidationError:
        return fallback_result("INVALID_DECISION")

    check = check_decision(decision, retrieved_clause_ids)

    if not check.passes_initial_checks:
        return fallback_result("GUARD_REJECTED")

    return ScreeningResult(
        status="PENDING_CHECKS",
        decision=decision,
        fallback=None,
        simulation_id=None,
    )
