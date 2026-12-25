"""Generate a preliminary synthetic restaurants table."""

import numpy as np
import pandas as pd

CUISINES = [
    "North Indian",
    "Biryani",
    "South Indian",
    "Chinese",
    "Pizza",
    "Desserts",
]


def generate_restaurants(
    orders: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate one synthetic restaurant record per valid restaurant key.

    Attributes are simulated placeholders, not verified restaurant data.
    The same keys and seed produce the same result.
    """
    if "restaurant_key" not in orders.columns:
        raise ValueError("Missing required column: restaurant_key")

    keys = (
        orders["restaurant_key"]
        .astype("string")
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)
    count = len(keys)

    restaurants = pd.DataFrame(
        {
            "restaurant_key": keys,
            "cuisine_primary": rng.choice(CUISINES, size=count),
            "simulated_prep_baseline_min": rng.uniform(8.0, 30.0, size=count).round(2),
            "kitchen_capacity": rng.integers(2, 13, size=count),
            "rating": rng.uniform(3.0, 5.0, size=count).round(2),
            "is_cloud_kitchen": rng.random(count) < 0.25,
        }
    )

    return restaurants
