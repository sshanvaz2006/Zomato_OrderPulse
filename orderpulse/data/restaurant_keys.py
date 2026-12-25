"""Create temporary restaurant grouping keys from coordinates."""

import pandas as pd


def add_restaurant_key(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a coordinate-based restaurant key."""
    result = orders.copy()

    latitude = pd.to_numeric(
        result["Restaurant_latitude"],
        errors="coerce",
    )

    longitude = pd.to_numeric(
        result["Restaurant_longitude"],
        errors="coerce",
    )

    # Round to six decimal places before creating the key.
    latitude_text = latitude.round(6).astype("string")
    longitude_text = longitude.round(6).astype("string")

    key = "restaurant_" + latitude_text + "_" + longitude_text

    # Missing coordinates must not produce a usable key.
    result["restaurant_key"] = key.where(latitude.notna() & longitude.notna())

    return result
