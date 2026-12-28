"""Tests for hypothetical context-feature preparation."""

import pandas as pd
import pytest

from orderpulse.features.model_inputs import CANDIDATE_FEATURE_COLUMNS
from scripts.compare_context_baselines import (
    CONTEXT_COLUMNS,
    prepare_comparison_features,
)


def sample_orders() -> pd.DataFrame:
    """Return small fictional input rows."""
    frame = pd.DataFrame(
        {
            name: [1.0, 2.0]
            for name in CANDIDATE_FEATURE_COLUMNS
            if name not in {"restaurant_key", "zone_key"}
        }
    )
    frame["restaurant_key"] = ["R1", None]
    frame["zone_key"] = ["Z1", "Z2"]

    for name in CONTEXT_COLUMNS:
        frame[name] = [" example ", None]

    frame["delay_min"] = [5.0, 20.0]
    return frame


def test_context_is_prepared_without_modifying_input() -> None:
    orders = sample_orders()
    original = orders.copy(deep=True)

    result = prepare_comparison_features(orders, include_context=True)

    pd.testing.assert_frame_equal(orders, original)
    assert result["Weatherconditions"].tolist() == ["example", "__MISSING__"]
    assert "delay_min" not in result.columns


def test_existing_features_do_not_require_context() -> None:
    orders = sample_orders().drop(columns=list(CONTEXT_COLUMNS))

    result = prepare_comparison_features(orders, include_context=False)

    assert list(result.columns) == CANDIDATE_FEATURE_COLUMNS


def test_missing_context_is_rejected_when_requested() -> None:
    orders = sample_orders().drop(columns=["Festival"])

    with pytest.raises(ValueError, match="Missing context"):
        prepare_comparison_features(orders, include_context=True)
