"""Integration tests for the current OrderPulse data flow."""

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.labels import add_labels
from orderpulse.data.restaurant_keys import add_restaurant_key
from orderpulse.data.timestamps import add_timestamps
from orderpulse.data.zones import add_zone_key
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.features.rolling import add_kitchen_load
from orderpulse.features.temporal import add_temporal_features
from orderpulse.features.zone_rolling import add_zone_order_count


def sample_raw_orders() -> pd.DataFrame:
    """Create a small synthetic version of the raw order data."""
    return pd.DataFrame(
        {
            "ID": ["order-a", "order-b", "order-c", "order-d"],
            "Delivery_person_Age": ["30", "31", "32", "33"],
            "Delivery_person_Ratings": ["4.5", "4.2", "4.0", "4.1"],
            "multiple_deliveries": ["0", "0", "1", "0"],
            "Time_taken(min)": ["(min) 24", "(min) 45", "(min) 30", "(min) 20"],
            "Order_Date": ["21-03-2022"] * 4,
            "Time_Orderd": ["10:00:00", "10:10:00", "NaN ", "10:20:00"],
            "Time_Order_picked": ["10:05:00", "10:15:00", "11:00:00", "10:25:00"],
            "City": ["Urban"] * 4,
            "Restaurant_latitude": [12.9, 12.9, 12.9, 0.0],
            "Restaurant_longitude": [77.6, 77.6, 77.6, 0.0],
            "Delivery_location_latitude": [12.9, 12.9, 12.9, 13.0],
            "Delivery_location_longitude": [77.6, 77.6, 77.6, 77.7],
        }
    )


def build_current_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Run the current data steps on a small DataFrame."""
    orders = clean_orders(raw)
    orders, _ = clean_coordinates(orders)
    orders = add_timestamps(orders)
    orders = add_restaurant_key(orders)
    orders = add_zone_key(orders)
    orders = add_distance_feature(orders)
    orders = add_promised_eta(orders)
    orders = add_labels(orders)
    orders = add_temporal_features(orders)
    orders = add_kitchen_load(orders)
    orders = add_zone_order_count(orders)

    return orders


def test_current_steps_work_together() -> None:
    """Valid rows should receive features and simulated labels."""
    result = build_current_data(sample_raw_orders())

    # The row with zero restaurant coordinates should be excluded.
    assert len(result) == 3

    # Both valid timed orders belong to the same restaurant and zone.
    assert result.loc[0, "kitchen_load_30m"] == 0
    assert result.loc[1, "kitchen_load_30m"] == 1
    assert result.loc[1, "zone_order_count_60m"] == 1

    # The second order is 25 minutes later than its synthetic ETA.
    assert result.loc[1, "delay_min"] == 25
    assert result.loc[1, "sla_breach"] == 1

    # A missing placement time remains missing.
    assert pd.isna(result.loc[2, "order_placed_at"])


def test_actual_delivery_time_is_not_an_input_feature() -> None:
    """Changing the delivery outcome should not alter selected inputs."""
    original = sample_raw_orders()
    changed = original.copy()

    # Change only the actual delivery outcome for the first order.
    changed.loc[0, "Time_taken(min)"] = "(min) 50"

    original_features = select_candidate_features(build_current_data(original))
    changed_features = select_candidate_features(build_current_data(changed))

    pd.testing.assert_frame_equal(original_features, changed_features)

    assert "Time_taken(min)" not in original_features.columns
    assert "delay_min" not in original_features.columns
    assert "sla_breach" not in original_features.columns
