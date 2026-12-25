"""Basic leakage checks for the current OrderPulse features."""

import pandas as pd

from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta
from orderpulse.features.temporal import add_temporal_features


def make_order() -> pd.DataFrame:
    """Create an order with both placement-time and future information."""
    return pd.DataFrame(
        {
            "Restaurant_latitude": [12.9],
            "Restaurant_longitude": [77.6],
            "Delivery_location_latitude": [13.0],
            "Delivery_location_longitude": [77.7],
            "City": ["Urban"],
            "order_placed_at": pd.to_datetime(["2022-03-21 10:00:00"]).tz_localize("Asia/Kolkata"),
            "Time_taken(min)": [30],
            "picked_up_at": pd.to_datetime(["2022-03-21 10:10:00"]).tz_localize("Asia/Kolkata"),
        }
    )


def selected_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Calculate only the features covered by this test."""
    result = add_distance_feature(orders)
    result = add_promised_eta(result)
    result = add_temporal_features(result)

    return result[
        [
            "distance_km",
            "promised_eta_min",
            "order_hour",
            "day_of_week",
            "hour_sin",
            "hour_cos",
        ]
    ]


def test_features_do_not_depend_on_future_delivery_data() -> None:
    """Changing future values should not change these input features."""
    original = make_order()
    changed = original.copy()

    # These values would only be known later in the order lifecycle.
    changed.loc[0, "Time_taken(min)"] = 50
    changed.loc[0, "picked_up_at"] = pd.Timestamp(
        "2022-03-21 10:25:00",
        tz="Asia/Kolkata",
    )

    before = selected_features(original)
    after = selected_features(changed)

    pd.testing.assert_frame_equal(before, after)
