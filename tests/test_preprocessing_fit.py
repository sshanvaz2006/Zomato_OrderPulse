"""Fictional tests for training-only preprocessing fitting."""

import pandas as pd
import pytest

from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.preprocessing_transform import transform_preliminary_inputs


def make_training_rows() -> pd.DataFrame:
    """Return fictional rows with the eight candidate numeric features."""
    return pd.DataFrame(
        {
            "distance_km": [2.0, 4.0, 6.0],
            "promised_eta_min": [20.0, 24.0, 28.0],
            "order_hour": [10.0, 12.0, 14.0],
            "day_of_week": [1.0, 2.0, 3.0],
            "hour_sin": [0.1, 0.2, 0.3],
            "hour_cos": [0.9, 0.8, 0.7],
            "kitchen_load_30m": [1.0, 2.0, 3.0],
            "zone_order_count_60m": [4.0, 5.0, 6.0],
            "restaurant_key": ["rest-a", "rest-b", "rest-a"],
            "zone_key": ["zone-a", "zone-b", "zone-a"],
        }
    )


def test_fits_training_rows_and_transforms_unknown_category() -> None:
    training = make_training_rows()
    state = fit_preprocessing_state(training)

    validation = training.iloc[[0]].copy()
    validation.loc[validation.index[0], "restaurant_key"] = "new-restaurant"

    prepared = transform_preliminary_inputs(validation, state)

    assert len(state.feature_names) == 8
    assert state.imputer_medians[0] == 4.0
    assert "new-restaurant" not in state.category_mappings["restaurant_key"]
    assert prepared.categories["restaurant"].tolist() == [0]
    assert prepared.dense.shape == (1, 32)


def test_rejects_all_missing_numeric_feature() -> None:
    training = make_training_rows()
    training["distance_km"] = None

    with pytest.raises(ValueError, match="no observed training values"):
        fit_preprocessing_state(training)


def test_rejects_infinite_numeric_value() -> None:
    training = make_training_rows()
    training.loc[0, "distance_km"] = float("inf")

    with pytest.raises(ValueError, match="infinity"):
        fit_preprocessing_state(training)
