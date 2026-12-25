"""Preliminary API request schemas."""

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from orderpulse.agent.tool_schemas import OrderId


class RiskScoreRequest(BaseModel):
    """Validate the PRD's example risk-score request shape."""

    model_config = ConfigDict(extra="forbid")

    order_id: OrderId
    restaurant_id: str = Field(min_length=1, max_length=100)
    zone_id: str = Field(min_length=1, max_length=100)
    order_placed_at: AwareDatetime
    distance_km: float = Field(gt=0, allow_inf_nan=False)
    weather: str = Field(min_length=1, max_length=50)
    traffic_density: str = Field(min_length=1, max_length=50)
    is_festival: bool = Field(strict=True)

    # Accepted for request-shape compatibility only. It is not used by
    # this scaffold and must not become a feature without an availability check.
    kitchen_note: str | None = Field(default=None, max_length=500)
