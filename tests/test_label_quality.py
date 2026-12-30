"""Tests for provisional duration quality flags."""

import pandas as pd
import pytest

from orderpulse.data.label_quality import add_duration_quality_flags


def test_flags_timing_cases_without_changing_original() -> None:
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

    result = add_duration_quality_flags(frame)

    assert result["duration_assumption_quality"].tolist() == [
        "NO_TIMING_CONFLICT_DETECTED",
        "PICKUP_EQUALS_ASSUMED_DELIVERY",
        "PICKUP_AFTER_ASSUMED_DELIVERY",
        "UNASSESSED",
    ]
    assert len(result) == len(frame)
    assert "duration_assumption_quality" not in frame.columns


def test_missing_input_column_is_rejected() -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        add_duration_quality_flags(pd.DataFrame())
