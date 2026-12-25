"""Select preliminary input features for an order-placement prediction."""

import pandas as pd

# These features are candidates only when their source information
# is available at the time the prediction is made.
CANDIDATE_FEATURE_COLUMNS = [
    "distance_km",
    "promised_eta_min",
    "order_hour",
    "day_of_week",
    "hour_sin",
    "hour_cos",
    "kitchen_load_30m",
    "zone_order_count_60m",
    "restaurant_key",
    "zone_key",
]


def select_candidate_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Return only the currently approved candidate input columns."""
    missing_columns = [
        column for column in CANDIDATE_FEATURE_COLUMNS if column not in orders.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing candidate feature columns: {missing_columns}")

    return orders.loc[:, CANDIDATE_FEATURE_COLUMNS].copy()
