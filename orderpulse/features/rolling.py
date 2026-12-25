"""Leakage-aware rolling order-count features."""

import numpy as np
import pandas as pd


def add_kitchen_load(orders: pd.DataFrame) -> pd.DataFrame:
    """Count earlier orders for each restaurant in the prior 30 minutes.

    The window includes the 30-minute boundary and excludes the current
    timestamp. Orders with the same timestamp do not count one another.
    Rows missing a restaurant key or timestamp receive a missing count.
    """
    result = orders.copy()

    # Work with row positions so the original index and order are preserved.
    work = result[["restaurant_key", "order_placed_at"]].copy()
    work["_position"] = np.arange(len(work))

    valid = work.loc[work["restaurant_key"].notna() & work["order_placed_at"].notna()].copy()

    counts = pd.array([pd.NA] * len(result), dtype="Int64")

    if not valid.empty:
        # Combine equal restaurant/timestamp pairs before rolling.
        # This ensures equal timestamps never count one another.
        events = (
            valid.groupby(
                ["restaurant_key", "order_placed_at"],
                as_index=False,
                sort=True,
            )
            .size()
            .rename(columns={"size": "orders_at_time"})
        )

        events = events.sort_values(["restaurant_key", "order_placed_at"])

        rolling_counts = (
            events.groupby("restaurant_key")
            .rolling(
                "30min",
                on="order_placed_at",
                closed="left",
            )["orders_at_time"]
            .sum()
            .fillna(0)
            .reset_index()
            .rename(columns={"orders_at_time": "kitchen_load_30m"})
        )

        matched = valid.merge(
            rolling_counts,
            on=["restaurant_key", "order_placed_at"],
            how="left",
            validate="many_to_one",
            sort=False,
        )

        positions = matched["_position"].to_numpy(dtype=int)
        counts[positions] = matched["kitchen_load_30m"].to_numpy(dtype="int64")

    result["kitchen_load_30m"] = counts

    return result
