"""Add the delivery-distance feature to order data."""

import pandas as pd

from orderpulse.features.geo import haversine_distance_km


def add_distance_feature(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of orders with straight-line distance in kilometres."""
    result = orders.copy()

    result["distance_km"] = haversine_distance_km(
        result["Restaurant_latitude"],
        result["Restaurant_longitude"],
        result["Delivery_location_latitude"],
        result["Delivery_location_longitude"],
    )

    return result
