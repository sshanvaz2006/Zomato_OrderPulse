"""Fictional feature-based inference; not a production risk endpoint."""

import asyncio
import math
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()


class FictionalFeatures(BaseModel):
    """Explicit model features for a fabricated example."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    distance_km: float = Field(gt=0, le=100)
    promised_eta_min: float = Field(gt=0, le=300)
    order_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    kitchen_load_30m: float = Field(ge=0, le=100000)
    zone_order_count_60m: float = Field(ge=0, le=100000)
    restaurant_key: str = Field(min_length=1, max_length=100)
    zone_key: str = Field(min_length=1, max_length=100)


class FeatureDemoResponse(BaseModel):
    """Labelled experimental output with no authorization effect."""

    scenario: str = "fictional_supplied_features"
    predicted_delay_min: float
    breach_score: float
    model_status: str = "preliminary_not_promoted"
    notice: str = (
        "Fictional development use only. Calibration is inadequate. "
        "Do not use for real orders or resolution actions."
    )


def score_features(features: FictionalFeatures) -> tuple[float, float]:
    """Load trusted local artifact and score explicitly supplied features."""
    import pandas as pd
    import torch

    from orderpulse.models.preprocessing_transform import (
        transform_preliminary_inputs,
    )
    from orderpulse.models.temperature import apply_temperature
    from scripts.demo_calibrated_artifact import load_preliminary_artifact

    artifact = Path("artifacts/models/preliminary_chronological_v1")
    model, state, temperature = load_preliminary_artifact(artifact)
    model.eval()

    row = features.model_dump()
    row["hour_sin"] = math.sin(2 * math.pi * features.order_hour / 24)
    row["hour_cos"] = math.cos(2 * math.pi * features.order_hour / 24)

    inputs = transform_preliminary_inputs(pd.DataFrame([row]), state)

    with torch.no_grad():
        delay, logit = model(
            inputs.dense,
            inputs.categories,
            inputs.text_embedding,
            inputs.text_available,
        )

    return (
        float(delay.item()),
        float(apply_temperature(logit.numpy(), temperature)[0]),
    )


@router.post(
    "/v1/demo/risk-from-features",
    response_model=FeatureDemoResponse,
    responses={503: {"description": "Local demo model is unavailable."}},
)
async def fictional_feature_risk(
    features: FictionalFeatures,
) -> FeatureDemoResponse:
    """Score supplied fictional features; no action or audit is performed."""
    try:
        delay, score = await asyncio.to_thread(score_features, features)
        if not math.isfinite(delay) or not math.isfinite(score):
            raise ValueError("Non-finite output")
        if not 0 <= score <= 1:
            raise ValueError("Invalid score")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        raise HTTPException(
            status_code=503,
            detail="Fictional demo model is unavailable or invalid.",
        ) from None

    return FeatureDemoResponse(
        predicted_delay_min=delay,
        breach_score=score,
    )
