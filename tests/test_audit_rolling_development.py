"""Tests for the development rolling-feature audit."""

import pandas as pd

from scripts.audit_rolling_development import audit, recompute


def test_future_event_does_not_change_prior_counts() -> None:
    frame = pd.DataFrame(
        {
            "restaurant_key": ["r1", "r1", "r1"],
            "zone_key": ["z1", "z1", "z1"],
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-01 12:00:00",
                    "2022-03-01 12:00:00",
                    "2022-03-01 12:15:00",
                ]
            ),
        }
    )
    saved = recompute(frame)

    result = audit(saved)

    assert result["saved_vs_recomputed_mismatches"] == {
        "kitchen_load_30m": 0,
        "zone_order_count_60m": 0,
    }
    assert result["changed_after_future_event"] == {
        "kitchen_load_30m": 0,
        "zone_order_count_60m": 0,
    }


def test_altered_saved_count_is_detected() -> None:
    frame = pd.DataFrame(
        {
            "restaurant_key": ["r1", "r1"],
            "zone_key": ["z1", "z1"],
            "order_placed_at": pd.to_datetime(
                ["2022-03-01 12:00:00", "2022-03-01 12:15:00"]
            ),
        }
    )
    saved = recompute(frame)
    saved.loc[1, "kitchen_load_30m"] = 99

    result = audit(saved)

    assert result["saved_vs_recomputed_mismatches"] == {
        "kitchen_load_30m": 1,
        "zone_order_count_60m": 0,
    }
