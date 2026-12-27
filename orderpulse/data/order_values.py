"""Generate preliminary fictional order values."""

import numpy as np
import pandas as pd

# Assumed medians for synthetic development data, not observed prices.
CUISINE_MEDIANS_INR = {
    "South Indian": 340.0,
    "Pizza": 420.0,
    "Chinese": 380.0,
    "North Indian": 390.0,
    "Biryani": 400.0,
    "Desserts": 300.0,
}


def add_fictional_order_values(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Add seeded fictional values without modifying the input tables.

    Identical rows in identical order with the same seed reproduce values.
    Reordering rows can change assignments. Values are not real basket prices.
    """
    if not orders.columns.is_unique or not restaurants.columns.is_unique:
        raise ValueError("Input columns must be unique")

    if "order_value_inr" in orders.columns:
        raise ValueError("Orders already contain order_value_inr")

    if "restaurant_key" not in orders.columns:
        raise ValueError("Orders need restaurant_key")

    required = {"restaurant_key", "cuisine_primary"}
    if not required.issubset(restaurants.columns):
        raise ValueError("Restaurants need restaurant_key and cuisine_primary")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    keys = restaurants["restaurant_key"]
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError("Restaurant keys must be non-missing and unique")

    cuisine_by_key = restaurants.set_index("restaurant_key")["cuisine_primary"]
    cuisine = orders["restaurant_key"].map(cuisine_by_key).astype("string")
    medians = cuisine.map(CUISINE_MEDIANS_INR)

    if medians.isna().any():
        raise ValueError("Every order needs a known fictional cuisine")

    rng = np.random.default_rng(seed)
    values = rng.lognormal(
        mean=np.log(medians.to_numpy(dtype=np.float64)),
        sigma=0.65,
    )

    result = orders.copy()
    result["order_value_inr"] = np.clip(values, 1.0, 4500.0).round(2).astype(
        np.float32
    )
    return result
