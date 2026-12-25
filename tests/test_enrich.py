"""Tests for preliminary synthetic prep-log generation."""

import pandas as pd

from orderpulse.data.enrich import generate_prep_logs


def sample_orders() -> pd.DataFrame:
    """Create sample orders with valid and missing timestamps."""
    return pd.DataFrame(
        {
            "ID": ["order-1", "order-2", "order-3"],
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-21 10:00:00",
                    "2022-03-21 23:55:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
            "picked_up_at": pd.to_datetime(
                [
                    "2022-03-21 10:10:00",
                    "2022-03-22 00:05:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
        }
    )


def test_generation_is_reproducible() -> None:
    """The same data and seed should give the same synthetic results."""
    orders = sample_orders()

    first = generate_prep_logs(orders, seed=42)
    second = generate_prep_logs(orders, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_event_times_are_in_order() -> None:
    """Generated events must not occur outside placement and pickup."""
    orders = sample_orders()
    result = generate_prep_logs(orders, seed=42)

    valid = result["food_ready_at"].notna()

    assert (result.loc[valid, "accepted_at"] >= orders.loc[valid, "order_placed_at"]).all()

    assert (result.loc[valid, "food_ready_at"] >= result.loc[valid, "accepted_at"]).all()

    assert (result.loc[valid, "food_ready_at"] <= orders.loc[valid, "picked_up_at"]).all()


def test_missing_source_timestamps_stay_missing() -> None:
    """Missing order timestamps should not produce guessed prep events."""
    result = generate_prep_logs(sample_orders(), seed=42)

    assert pd.isna(result.loc[2, "accepted_at"])
    assert pd.isna(result.loc[2, "food_ready_at"])


def test_does_not_change_original_data() -> None:
    """Generating synthetic logs should not modify the input."""
    original = sample_orders()
    before = original.copy(deep=True)

    generate_prep_logs(original, seed=42)

    pd.testing.assert_frame_equal(original, before)
