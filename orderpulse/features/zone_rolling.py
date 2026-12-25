"""Leakage-aware 60-minute zone order counts."""

import numpy as np
import pandas as pd


def add_zone_order_count(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with earlier zone orders counted over 60 minutes.

    The window includes the 60-minute boundary and excludes the current
    timestamp. Orders at the same timestamp do not count one another.
    Missing zone keys or timestamps produce missing counts.
    """
    result = orders.copy()

    # Track row positions so the original order and index are preserved.
    work = result[["zone_key", "order_placed_at"]].copy()
    work["_position"] = np.arange(len(work))

    valid = work.loc[work["zone_key"].notna() & work["order_placed_at"].notna()].copy()

    counts = pd.array([pd.NA] * len(result), dtype="Int64")

    if not valid.empty:
        # Combine equal zone/timestamp pairs before calculating the window.
        events = (
            valid.groupby(
                ["zone_key", "order_placed_at"],
                as_index=False,
                sort=True,
            )
            .size()
            .rename(columns={"size": "orders_at_time"})
        )

        events = events.sort_values(["zone_key", "order_placed_at"])

        rolling_counts = (
            events.groupby("zone_key")
            .rolling(
                "60min",
                on="order_placed_at",
                closed="left",
            )["orders_at_time"]
            .sum()
            .fillna(0)
            .reset_index()
            .rename(columns={"orders_at_time": "zone_order_count_60m"})
        )

        matched = valid.merge(
            rolling_counts,
            on=["zone_key", "order_placed_at"],
            how="left",
            validate="many_to_one",
            sort=False,
        )

        positions = matched["_position"].to_numpy(dtype=int)
        counts[positions] = matched["zone_order_count_60m"].to_numpy(dtype="int64")

    result["zone_order_count_60m"] = counts

    return result
