"""Tests for the leakage-aware kitchen-load feature."""

import pandas as pd

from orderpulse.features.rolling import add_kitchen_load


def sample_orders() -> pd.DataFrame:
    """Create orders with repeated timestamps and two restaurants."""
    return pd.DataFrame(
        {
            "restaurant_key": ["A", "A", "A", "A", "B", "A"],
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-21 10:00:00",
                    "2022-03-21 10:10:00",
                    "2022-03-21 10:10:00",
                    "2022-03-21 10:30:00",
                    "2022-03-21 10:10:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
        }
    )


def test_counts_only_earlier_orders() -> None:
    """Both orders at 10:10 should count only the 10:00 order."""
    result = add_kitchen_load(sample_orders())

    assert result.loc[0, "kitchen_load_30m"] == 0
    assert result.loc[1, "kitchen_load_30m"] == 1
    assert result.loc[2, "kitchen_load_30m"] == 1


def test_includes_thirty_minute_boundary() -> None:
    """At 10:30, the 10:00 and both 10:10 orders should count."""
    result = add_kitchen_load(sample_orders())

    assert result.loc[3, "kitchen_load_30m"] == 3


def test_separates_restaurants_and_missing_times() -> None:
    """A different restaurant has no history; a missing time stays missing."""
    result = add_kitchen_load(sample_orders())

    assert result.loc[4, "kitchen_load_30m"] == 0
    assert pd.isna(result.loc[5, "kitchen_load_30m"])


def test_does_not_change_original_data() -> None:
    """Adding the feature should not modify the input DataFrame."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_kitchen_load(original)

    pd.testing.assert_frame_equal(original, before)
