"""Integration test for duration audit quality flags."""

import pandas as pd

from scripts.audit_duration_assumption import summarize_flags


def test_flag_counts_match_audit() -> None:
    frame = pd.DataFrame(
        {
            "order_placed_at": pd.to_datetime(
                ["2022-03-01 12:00"] * 4
            ),
            "picked_up_at": pd.to_datetime(
                [
                    "2022-03-01 12:05",
                    "2022-03-01 12:10",
                    "2022-03-01 12:15",
                    None,
                ]
            ),
            "Time_taken(min)": [10, 10, 10, 10],
        }
    )

    assert summarize_flags(frame) == {
        "UNASSESSED": 1,
        "NO_TIMING_CONFLICT_DETECTED": 1,
        "PICKUP_EQUALS_ASSUMED_DELIVERY": 1,
        "PICKUP_AFTER_ASSUMED_DELIVERY": 1,
    }
