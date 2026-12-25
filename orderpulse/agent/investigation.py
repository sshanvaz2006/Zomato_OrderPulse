"""Concurrent preliminary investigation of an order."""

import asyncio
import math
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.tool_results import OrderTimeline, RiskPrediction


@dataclass(frozen=True)
class InvestigationResult:
    """Validated result shapes or a safe unavailable status."""

    status: Literal["received", "unavailable", "timeout"]
    risk: RiskPrediction | None
    timeline: OrderTimeline | None


async def investigate_order(
    order_id: str,
    dispatcher: ToolDispatcher,
    budget: ToolBudget,
    timeout_seconds: float = 2.0,
) -> InvestigationResult:
    """Request risk and timeline concurrently through one shared budget.

    Schema validation does not establish calibration or provenance.
    """
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite")

    try:
        risk, timeline = await asyncio.wait_for(
            asyncio.gather(
                dispatcher.call(
                    "predict_order_risk",
                    {"order_id": order_id},
                    budget,
                ),
                dispatcher.call(
                    "get_order_timeline",
                    {"order_id": order_id},
                    budget,
                ),
                return_exceptions=True,
            ),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        return InvestigationResult(
            status="timeout",
            risk=None,
            timeline=None,
        )

    # Never return partial results as a complete investigation.
    if not isinstance(risk, dict) or not isinstance(timeline, dict):
        return InvestigationResult(
            status="unavailable",
            risk=None,
            timeline=None,
        )

    try:
        validated_risk = RiskPrediction.model_validate(risk)
        validated_timeline = OrderTimeline.model_validate(timeline)
    except ValidationError:
        return InvestigationResult(
            status="unavailable",
            risk=None,
            timeline=None,
        )

    if validated_risk.order_id != order_id or validated_timeline.order_id != order_id:
        return InvestigationResult(
            status="unavailable",
            risk=None,
            timeline=None,
        )

    return InvestigationResult(
        status="received",
        risk=validated_risk,
        timeline=validated_timeline,
    )
