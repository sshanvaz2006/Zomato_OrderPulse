"""Boundary and future-order checks for historical count features."""

from collections.abc import Callable

import pandas as pd
import pytest

from orderpulse.features.rolling import add_kitchen_load
from orderpulse.features.zone_rolling import add_zone_order_count


@pytest.mark.parametrize(
    ("feature_fn", "output_column", "window_minutes"),
    [
        (add_kitchen_load, "kitchen_load_30m", 30),
        (add_zone_order_count, "zone_order_count_60m", 60),
    ],
)
def test_boundary_same_time_and_future_orders(
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame],
    output_column: str,
    window_minutes: int,
) -> None:
    """Only orders in [prediction time - window, prediction time) count."""
    prediction_time = pd.Timestamp("2024-03-01 10:00:00")

    def rows(times: list[pd.Timestamp]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "restaurant_key": ["restaurant-a"] * len(times),
                "zone_key": ["zone-a"] * len(times),
                "order_placed_at": times,
            }
        )

    base_times = [
        prediction_time - pd.Timedelta(minutes=window_minutes),
        prediction_time - pd.Timedelta(minutes=1),
        prediction_time,
    ]

    baseline = feature_fn(rows(base_times))
    assert baseline.loc[2, output_column] == 2

    extended = feature_fn(
        rows(
            base_times
            + [
                prediction_time,
                prediction_time + pd.Timedelta(minutes=1),
            ]
        )
    )

    assert extended.loc[2, output_column] == 2
    assert extended.loc[3, output_column] == 2
