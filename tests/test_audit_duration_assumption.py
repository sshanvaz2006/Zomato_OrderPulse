"""Tests for the hypothetical duration-assumption audit."""

import pandas as pd

from scripts.audit_duration_assumption import audit


def test_detects_later_and_equal_pickup_times() -> None:
    frame = pd.DataFrame(
        {
            "order_placed_at": pd.to_datetime(
                ["2022-03-01 12:00"] * 3
            ),
            "picked_up_at": pd.to_datetime(
                [
                    "2022-03-01 12:05",
                    "2022-03-01 12:10",
                    "2022-03-01 12:15",
                ]
            ),
            "Time_taken(min)": [10, 10, 10],
        }
    )

    result = audit(frame)

    assert result["comparable_rows"] == 3
    assert result["pickup_after_assumed_delivery"] == 1
    assert result["pickup_equal_to_assumed_delivery"] == 1
