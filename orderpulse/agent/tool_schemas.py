"""Input schemas for the PRD's four agent tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

OrderId = Annotated[
    str,
    StringConstraints(pattern=r"^ZMT-[A-Z0-9]+(?:-[A-Z0-9]+)*-\d{8}-\d{6}$"),
]

ClauseId = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+(?:\.\d+)*$"),
]


class ToolArguments(BaseModel):
    """Shared strict validation settings for tool arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PredictOrderRiskArgs(ToolArguments):
    """Arguments for predict_order_risk."""

    order_id: OrderId


class SearchPolicyArgs(ToolArguments):
    """Arguments for search_zomato_policy_rag."""

    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: (
        Literal[
            "refund",
            "delay",
            "cold_food",
            "gold",
            "fraud",
            "escalation",
        ]
        | None
    ) = None
    is_gold: bool = False

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        """Reject queries containing only whitespace."""
        if not value.strip():
            raise ValueError("Query must not be blank")
        return value


class ExecuteResolutionActionArgs(ToolArguments):
    """Arguments for execute_resolution_action.

    Passing this schema does not authorise a credit or execute an action.
    """

    order_id: OrderId
    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(ge=0, le=500)
    message: str = Field(min_length=1, max_length=600)
    clause_ids: list[ClauseId] = Field(min_length=1)


class GetOrderTimelineArgs(ToolArguments):
    """Arguments for get_order_timeline."""

    order_id: OrderId
