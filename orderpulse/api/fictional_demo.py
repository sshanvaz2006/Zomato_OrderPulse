"""Explicitly fictional, local-only preliminary model demonstration."""

import asyncio
import math
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class FictionalRiskResponse(BaseModel):
    """A model smoke-test result, not a real order assessment."""

    scenario: str = "fabricated_example"
    predicted_delay_min: float
    breach_score: float
    model_status: str = "preliminary_not_promoted"
    notice: str = (
        "Fictional example only. Calibration is inadequate; "
        "do not use for real orders or resolution actions."
    )


def run_fictional_model() -> tuple[float, float]:
    """Load the local preliminary artifact and score fabricated inputs."""
    from scripts.demo_calibrated_artifact import (
        load_preliminary_artifact,
        score_fictional_example,
    )

    artifact = Path("artifacts/models/preliminary_chronological_v1")
    model, state, temperature = load_preliminary_artifact(artifact)
    model.eval()
    return score_fictional_example(model, state, temperature)


@router.get(
    "/v1/demo/fictional-risk",
    response_model=FictionalRiskResponse,
    responses={503: {"description": "Local demo artifact is unavailable."}},
)
async def fictional_risk() -> FictionalRiskResponse:
    """Run a fabricated example; never execute a resolution action."""
    try:
        delay, score = await asyncio.to_thread(run_fictional_model)
        if not math.isfinite(delay) or not math.isfinite(score):
            raise ValueError("Non-finite model output")
        if not 0 <= score <= 1:
            raise ValueError("Invalid breach score")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise HTTPException(
            status_code=503,
            detail="Fictional demo model is unavailable or invalid.",
        ) from None

    return FictionalRiskResponse(
        predicted_delay_min=delay,
        breach_score=score,
    )
