"""Create time-based features from order placement timestamps."""

import numpy as np
import pandas as pd


def add_temporal_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with features derived from order placement time."""
    result = orders.copy()

    timestamps = result["order_placed_at"]

    # Pandas uses Monday = 0 through Sunday = 6.
    result["order_hour"] = timestamps.dt.hour.astype("Int8")
    result["day_of_week"] = timestamps.dt.dayofweek.astype("Int8")

    # Cyclical encoding makes hours near midnight close to each other.
    hour = timestamps.dt.hour.astype(float)
    angle = 2 * np.pi * hour / 24

    result["hour_sin"] = np.sin(angle)
    result["hour_cos"] = np.cos(angle)

    return result
