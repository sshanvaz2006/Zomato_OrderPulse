"""Tests for preliminary model-input selection."""

import pandas as pd
import pytest

from orderpulse.features.model_inputs import (
    CANDIDATE_FEATURE_COLUMNS,
    select_candidate_features,
)


def sample_orders() -> pd.DataFrame:
    """Create one order with candidate features and future outcomes."""
    return pd.DataFrame(
        {
            "distance_km": [5.0],
            "promised_eta_min": [33],
            "order_hour": [10],
            "day_of_week": [0],
            "hour_sin": [0.5],
            "hour_cos": [-0.8],
            "kitchen_load_30m": [1],
            "zone_order_count_60m": [4],
            "restaurant_key": ["restaurant_a"],
            "zone_key": ["zone_a"],
            "Time_taken(min)": [45],
            "delay_min": [12],
            "sla_breach": [1],
        }
    )


def test_selects_only_candidate_features() -> None:
    """Future outcomes must not appear in the selected inputs."""
    result = select_candidate_features(sample_orders())

    assert list(result.columns) == CANDIDATE_FEATURE_COLUMNS
    assert "Time_taken(min)" not in result.columns
    assert "delay_min" not in result.columns
    assert "sla_breach" not in result.columns


def test_reports_missing_candidate_column() -> None:
    """A missing required feature should produce a clear error."""
    orders = sample_orders().drop(columns=["distance_km"])

    with pytest.raises(ValueError, match="distance_km"):
        select_candidate_features(orders)


def test_does_not_change_original_data() -> None:
    """Selecting inputs should leave the original data unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    select_candidate_features(original)

    pd.testing.assert_frame_equal(original, before)
