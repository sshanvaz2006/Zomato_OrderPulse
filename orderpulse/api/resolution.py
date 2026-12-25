"""Preliminary resolution endpoint with a safe unavailable fallback."""

import asyncio
import os
import sqlite3
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orderpulse.agent.durable_ledger import DurableSimulationLedger
from orderpulse.agent.fallback import make_fallback
from orderpulse.agent.tool_schemas import OrderId


class ResolveRequest(BaseModel):
    """Preliminary request matching the PRD's example fields."""

    model_config = ConfigDict(extra="forbid")

    order_id: OrderId
    customer_id: str = Field(pattern=r"^CUS-\d{8}$")
    channel: str = Field(min_length=1, max_length=30)
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only messages."""
        if not value.strip():
            raise ValueError("Message must not be blank")
        return value


class ResolveFallbackResponse(BaseModel):
    """Explicit unavailable response; no action or ticket was created."""

    decision: Literal["ESCALATE"]
    credit_inr: Literal[0]
    policy_clauses: list[str]
    customer_message: str
    escalated: Literal[False]
    review_ticket_created: Literal[False]
    guardrail_flags: list[str]
    trace_id: str
    latency_ms: None = None
    simulation_id: str | None = None
    audit_recorded: bool = False


router = APIRouter()


@router.post(
    "/v1/agent/resolve",
    status_code=503,
    response_model=ResolveFallbackResponse,
)
async def resolve(_request: ResolveRequest) -> ResolveFallbackResponse:
    """Return a safe fallback, optionally recording a simulated event."""
    fallback = make_fallback("POLICY_UNAVAILABLE")
    trace_id = f"tr_{uuid4().hex}"
    flags: list[str] = [fallback.reason]

    simulation_id: str | None = None
    database_path = os.environ.get("ORDERPULSE_SIMULATION_DB")

    if database_path:

        def record_simulation() -> str:
            ledger = DurableSimulationLedger(database_path)
            record = ledger.record_escalation(trace_id, fallback)
            return record.simulation_id

        try:
            simulation_id = await asyncio.to_thread(record_simulation)
        except (OSError, sqlite3.Error, ValueError):
            flags.append("AUDIT_UNAVAILABLE")
    else:
        flags.append("AUDIT_NOT_CONFIGURED")

    return ResolveFallbackResponse(
        decision=fallback.action,
        credit_inr=fallback.credit_inr,
        policy_clauses=[],
        customer_message=fallback.customer_message,
        escalated=False,
        review_ticket_created=False,
        guardrail_flags=flags,
        trace_id=trace_id,
        simulation_id=simulation_id,
        audit_recorded=simulation_id is not None,
    )
