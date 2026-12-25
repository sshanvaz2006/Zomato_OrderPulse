"""Preliminary risk-scoring API route."""

from fastapi import APIRouter, HTTPException

from orderpulse.api.schemas import RiskScoreRequest

router = APIRouter()


@router.post(
    "/v1/risk/score",
    responses={503: {"description": "Calibrated risk model is not available."}},
)
async def score_risk(_request: RiskScoreRequest) -> None:
    """Fail safely until a validated, calibrated model is connected."""
    raise HTTPException(
        status_code=503,
        detail="Risk scoring is not available: calibrated model not loaded.",
    )
