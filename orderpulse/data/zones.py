"""Create preliminary geographical zone keys."""

import numpy as np
import pandas as pd

# Fixed approximate India bounding box and 0.1-degree grid.
# The final edge is extended slightly to include the upper boundary.
LATITUDE_EDGES = np.linspace(6.0, 38.0, 321)
LONGITUDE_EDGES = np.linspace(68.0, 98.0, 301)

LATITUDE_EDGES[-1] = np.nextafter(38.0, np.inf)
LONGITUDE_EDGES[-1] = np.nextafter(98.0, np.inf)


def add_zone_key(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a preliminary zone key from restaurant coordinates."""
    result = orders.copy()

    latitude = pd.to_numeric(
        result["Restaurant_latitude"],
        errors="coerce",
    )

    longitude = pd.to_numeric(
        result["Restaurant_longitude"],
        errors="coerce",
    )

    # Fixed grid boundaries do not learn anything from the test data.
    latitude_bin = pd.cut(
        latitude,
        bins=LATITUDE_EDGES.tolist(),
        labels=False,
        right=False,
        include_lowest=True,
    ).astype("Int64")

    longitude_bin = pd.cut(
        longitude,
        bins=LONGITUDE_EDGES.tolist(),
        labels=False,
        right=False,
        include_lowest=True,
    ).astype("Int64")

    valid = latitude_bin.notna() & longitude_bin.notna()

    zone_key = "zone_" + latitude_bin.astype("string") + "_" + longitude_bin.astype("string")

    result["zone_key"] = zone_key.where(valid)

    return result
