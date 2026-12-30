"""Fixed fictional investigation for the local browser demonstration."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ValidationError

from orderpulse.agent.budget import ToolBudget, ToolCallLimitExceeded
from orderpulse.agent.dispatcher import ToolDispatcher, ToolUnavailableError
from orderpulse.agent.investigation import investigate_order
from orderpulse.agent.ledger import SimulationLedger
from orderpulse.agent.tool_results import OrderTimeline, RiskPrediction
from orderpulse.agent.tool_schemas import ToolArguments
from orderpulse.agent.workflow import screen_proposal

router = APIRouter()

ORDER_ID = "ZMT-DEMO-20220329-000001"


async def fictional_risk(_args: ToolArguments) -> dict[str, object]:
    """Return a fixed example, not a model prediction."""
    return {
        "order_id": ORDER_ID,
        "predicted_delay_min": 3.0,
        "sla_breach_probability": 0.2,
        "risk_band": "LOW",
        "top_drivers": ["fictional fixture"],
        "model_version": "fictional-fixture-not-calibrated",
    }


async def fictional_timeline(_args: ToolArguments) -> dict[str, object]:
    """Return fixed fictional events."""
    return {
        "order_id": ORDER_ID,
        "order_placed_at": "2022-03-29T12:00:00+05:30",
        "picked_up_at": "2022-03-29T12:15:00+05:30",
    }


async def fictional_policy(_args: ToolArguments) -> dict[str, object]:
    """Return an empty, explicitly unverified policy fixture."""
    return {"policy_verified": False, "chunks": []}


class FictionalInvestigationResponse(BaseModel):
    """Clearly labelled simulation; no real action is performed."""

    scenario: Literal["fixed_fictional_example"] = "fixed_fictional_example"
    risk: RiskPrediction
    timeline: OrderTimeline
    tool_calls_used: int
    policy_verified: Literal[False] = False
    fallback_reason: str
    fallback_credit_inr: int
    simulated_record_created: bool
    real_ticket_created: Literal[False] = False
    real_credit_issued: Literal[False] = False
    notice: str = (
        "Fixed fictional fixtures only. No real prediction, official policy, "
        "customer action, credit, or support ticket."
    )


@router.post(
    "/v1/demo/fictional-investigation",
    response_model=FictionalInvestigationResponse,
)
async def fictional_investigation() -> FictionalInvestigationResponse:
    """Run a fixed three-tool example and return a zero-credit fallback."""
    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": fictional_risk,
            "get_order_timeline": fictional_timeline,
            "search_zomato_policy_rag": fictional_policy,
        }
    )
    budget = ToolBudget()

    investigation = await investigate_order(ORDER_ID, dispatcher, budget)
    if (
        investigation.status != "received"
        or investigation.risk is None
        or investigation.timeline is None
    ):
        raise HTTPException(
            status_code=503,
            detail="Fictional investigation is unavailable.",
        )

    try:
        policy = await dispatcher.call(
            "search_zomato_policy_rag",
            {"query": "fictional late delivery", "k": 3},
            budget,
        )
    except (ToolUnavailableError, ToolCallLimitExceeded, ValidationError):
        raise HTTPException(
            status_code=503,
            detail="Fictional policy tool is unavailable.",
        ) from None
    if policy.get("policy_verified") is not False or policy.get("chunks") != []:
        raise HTTPException(
            status_code=503,
            detail="Fictional policy fixture is invalid.",
        )

    # This ledger is local to this request and is discarded afterwards.
    ledger = SimulationLedger()
    result = screen_proposal(
        request_id="fixed-fictional-demo",
        model_response=None,
        retrieved_clause_ids=set(),
        policies_verified=False,
        ledger=ledger,
    )

    if result.status != "FALLBACK" or result.fallback is None:
        raise HTTPException(
            status_code=503,
            detail="Fictional fallback is unavailable.",
        )

    return FictionalInvestigationResponse(
        risk=investigation.risk,
        timeline=investigation.timeline,
        tool_calls_used=budget.used,
        fallback_reason=result.fallback.reason,
        fallback_credit_inr=result.fallback.credit_inr,
        simulated_record_created=len(ledger.entries()) == 1,
    )
