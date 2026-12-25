"""Preliminary validated results for investigation tools."""

from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from orderpulse.agent.tool_schemas import OrderId

Driver = Annotated[str, StringConstraints(min_length=1, max_length=100)]


class ToolResult(BaseModel):
    """Shared validation settings for tool results."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RiskPrediction(ToolResult):
    """Risk result shape; this schema does not prove calibration."""

    order_id: OrderId
    predicted_delay_min: float = Field(strict=True, allow_inf_nan=False)
    sla_breach_probability: float = Field(
        ge=0,
        le=1,
        strict=True,
        allow_inf_nan=False,
    )
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[Driver] = Field(max_length=20)
    model_version: str = Field(min_length=1, max_length=100)
    latency_ms: float | None = Field(
        default=None,
        ge=0,
        strict=True,
        allow_inf_nan=False,
    )

    @field_validator("model_version")
    @classmethod
    def model_version_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only model versions."""
        if not value.strip():
            raise ValueError("model_version must not be blank")
        return value


class OrderTimeline(ToolResult):
    """Timeline with optional events and timezone-aware timestamps."""

    order_id: OrderId
    order_placed_at: AwareDatetime
    accepted_at: AwareDatetime | None = None
    food_ready_at: AwareDatetime | None = None
    picked_up_at: AwareDatetime | None = None
    delivered_at: AwareDatetime | None = None
    last_rider_ping_at: AwareDatetime | None = None
    current_eta_min: float | None = Field(
        default=None,
        ge=0,
        strict=True,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_event_order(self) -> Self:
        """Reject supplied order events that run backwards in time."""
        previous = self.order_placed_at

        events = [
            ("accepted_at", self.accepted_at),
            ("food_ready_at", self.food_ready_at),
            ("picked_up_at", self.picked_up_at),
            ("delivered_at", self.delivered_at),
        ]

        for name, current in events:
            if current is not None:
                if current < previous:
                    raise ValueError(f"{name} occurs before an earlier event")
                previous = current

        return self
