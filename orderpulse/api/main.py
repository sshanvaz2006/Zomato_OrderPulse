"""Initial FastAPI application for OrderPulse."""

from typing import Literal

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from orderpulse.api.demo_ui import router as demo_ui_router
from orderpulse.api.feature_demo import router as feature_demo_router
from orderpulse.api.fictional_demo import router as fictional_demo_router
from orderpulse.api.investigation_demo import router as investigation_demo_router
from orderpulse.api.resolution import router as resolution_router
from orderpulse.api.resolution_stream import router as stream_router
from orderpulse.api.risk import router as risk_router


class HealthResponse(BaseModel):
    """Liveness response with current development limitations."""

    service: Literal["orderpulse"] = "orderpulse"
    status: Literal["degraded"] = "degraded"
    risk_model: Literal["not_loaded"] = "not_loaded"
    policy_index: Literal["not_loaded"] = "not_loaded"
    resolution_agent: Literal["not_ready"] = "not_ready"


app = FastAPI(
    title="OrderPulse API",
    version="0.1.0-dev",
    description="Development API. Model and policy services are not ready.",
)


@app.get("/", include_in_schema=False)
async def home() -> RedirectResponse:
    """Open the local demo from the main address."""
    return RedirectResponse(url="/demo", status_code=307)


@app.get("/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report API liveness and current development status."""
    return HealthResponse()


app.include_router(risk_router)

app.include_router(resolution_router)

app.include_router(stream_router)

app.include_router(fictional_demo_router)

app.include_router(investigation_demo_router)

app.include_router(feature_demo_router)

app.include_router(demo_ui_router)
