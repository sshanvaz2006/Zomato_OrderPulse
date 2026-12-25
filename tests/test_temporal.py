"""Tests for order placement time features."""

import numpy as np
import pandas as pd

from orderpulse.features.temporal import add_temporal_features


def sample_orders() -> pd.DataFrame:
    """Create sample timestamps in India local time."""
    return pd.DataFrame(
        {
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-21 00:00:00",
                    "2022-03-21 06:00:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
        }
    )


def test_extracts_hour_and_day() -> None:
    """Monday at 6 AM should give hour 6 and day 0."""
    result = add_temporal_features(sample_orders())

    assert result.loc[1, "order_hour"] == 6
    assert result.loc[1, "day_of_week"] == 0


def test_cyclical_encoding() -> None:
    """Midnight and 6 AM should have expected sine and cosine values."""
    result = add_temporal_features(sample_orders())

    assert np.isclose(result.loc[0, "hour_sin"], 0.0)
    assert np.isclose(result.loc[0, "hour_cos"], 1.0)
    assert np.isclose(result.loc[1, "hour_sin"], 1.0)
    assert np.isclose(result.loc[1, "hour_cos"], 0.0)


def test_missing_timestamp_gives_missing_features() -> None:
    """A missing timestamp should not produce guessed time features."""
    result = add_temporal_features(sample_orders())

    assert pd.isna(result.loc[2, "order_hour"])
    assert pd.isna(result.loc[2, "hour_sin"])


def test_does_not_change_original_data() -> None:
    """Feature creation should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_temporal_features(original)

    pd.testing.assert_frame_equal(original, before)
