"""Diagnostic flags for a provisional delivery-duration assumption."""

import pandas as pd


def add_duration_quality_flags(orders: pd.DataFrame) -> pd.DataFrame:
    """Flag timing comparisons without changing or removing input rows.

    The comparison is hypothetical: it assumes Time_taken(min) begins at
    order placement. The source definition has not been confirmed.
    """
    required = {"order_placed_at", "picked_up_at", "Time_taken(min)"}
    missing = required - set(orders.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = orders.copy()
    duration = pd.to_numeric(result["Time_taken(min)"], errors="coerce")
    pickup_minutes = (
        result["picked_up_at"] - result["order_placed_at"]
    ).dt.total_seconds() / 60

    valid = (
        duration.notna()
        & pickup_minutes.notna()
        & duration.ge(0)
        & pickup_minutes.ge(0)
        & duration.lt(float("inf"))
        & pickup_minutes.lt(float("inf"))
    ).fillna(False)

    status = pd.Series(
        "UNASSESSED",
        index=result.index,
        dtype="string",
    )
    status.loc[valid] = "NO_TIMING_CONFLICT_DETECTED"
    status.loc[valid & pickup_minutes.eq(duration)] = (
        "PICKUP_EQUALS_ASSUMED_DELIVERY"
    )
    status.loc[valid & pickup_minutes.gt(duration)] = (
        "PICKUP_AFTER_ASSUMED_DELIVERY"
    )

    result["duration_assumption_quality"] = status
    return result
