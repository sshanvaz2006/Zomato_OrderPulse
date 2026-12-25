"""Create the simulated promised ETA required by the PRD."""

import pandas as pd

CITY_BASE_MINUTES = {
    "Metropolitian": 10,  # Spelling used in the source dataset.
    "Metropolitan": 10,
    "Urban": 12,
    "Semi-Urban": 16,
}


def add_promised_eta(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a synthetic promised ETA in minutes."""
    result = orders.copy()

    city = result["City"].astype("string").str.strip()
    city_base = city.map(CITY_BASE_MINUTES)

    distance = pd.to_numeric(result["distance_km"], errors="coerce")

    # Calculate only when both city type and distance are available.
    eta = 8 + (2.6 * distance) + city_base

    # The PRD asks for rounding and a range of 20 to 55 minutes.
    result["promised_eta_min"] = eta.round().clip(20, 55).astype("Int16")

    return result
