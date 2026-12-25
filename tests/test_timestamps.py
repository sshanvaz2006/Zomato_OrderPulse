"""Tests for OrderPulse timestamp creation."""

import pandas as pd

from orderpulse.data.timestamps import add_timestamps


def sample_orders() -> pd.DataFrame:
    """Create sample orders for timestamp tests."""
    return pd.DataFrame(
        {
            "Order_Date": pd.to_datetime(["2022-03-19", "2022-03-19", "2022-03-19", "2022-03-19"]),
            "Time_Orderd": [
                "10:00:00",
                "23:52:00",
                None,
                "25:00:00",
            ],
            "Time_Order_picked": [
                "10:10:00",
                "00:05:00",
                "12:00:00",
                "10:00:00",
            ],
        }
    )


def test_creates_normal_timestamps() -> None:
    """An ordinary pickup should stay on the order date."""
    result = add_timestamps(sample_orders())

    expected = pd.Timestamp("2022-03-19 10:10:00", tz="Asia/Kolkata")
    assert result.loc[0, "picked_up_at"] == expected


def test_handles_midnight_rollover() -> None:
    """A pickup after midnight should move to the next day."""
    result = add_timestamps(sample_orders())

    expected = pd.Timestamp("2022-03-20 00:05:00", tz="Asia/Kolkata")
    assert result.loc[1, "picked_up_at"] == expected


def test_handles_missing_order_time() -> None:
    """Missing order time should not produce guessed timestamps."""
    result = add_timestamps(sample_orders())

    assert pd.isna(result.loc[2, "order_placed_at"])
    assert pd.isna(result.loc[2, "picked_up_at"])


def test_rejects_invalid_time_of_day() -> None:
    """A time of 25:00 should not become a valid timestamp."""
    result = add_timestamps(sample_orders())

    assert pd.isna(result.loc[3, "order_placed_at"])


def test_does_not_change_original_data() -> None:
    """Timestamp creation should not change the input DataFrame."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_timestamps(original)

    pd.testing.assert_frame_equal(original, before)
