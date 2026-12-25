"""Tests for leakage-aware zone order counts."""

import pandas as pd

from orderpulse.features.zone_rolling import add_zone_order_count


def sample_orders() -> pd.DataFrame:
    """Create sample orders across two zones."""
    return pd.DataFrame(
        {
            "zone_key": ["A", "A", "A", "A", "B", "A"],
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-21 10:00:00",
                    "2022-03-21 10:30:00",
                    "2022-03-21 10:30:00",
                    "2022-03-21 11:00:00",
                    "2022-03-21 10:30:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
        }
    )


def test_same_timestamp_orders_do_not_count_each_other() -> None:
    """Both 10:30 orders should count only the earlier 10:00 order."""
    result = add_zone_order_count(sample_orders())

    assert result.loc[0, "zone_order_count_60m"] == 0
    assert result.loc[1, "zone_order_count_60m"] == 1
    assert result.loc[2, "zone_order_count_60m"] == 1


def test_includes_sixty_minute_boundary() -> None:
    """At 11:00, the 10:00 and both 10:30 orders should count."""
    result = add_zone_order_count(sample_orders())

    assert result.loc[3, "zone_order_count_60m"] == 3


def test_separates_zones_and_missing_times() -> None:
    """Another zone has separate history; missing time stays missing."""
    result = add_zone_order_count(sample_orders())

    assert result.loc[4, "zone_order_count_60m"] == 0
    assert pd.isna(result.loc[5, "zone_order_count_60m"])


def test_does_not_change_original_data() -> None:
    """Adding counts should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_zone_order_count(original)

    pd.testing.assert_frame_equal(original, before)
