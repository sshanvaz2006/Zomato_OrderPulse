"""Fictional tests for preliminary preprocessing transformation."""

import pandas as pd
import pytest
import torch

from orderpulse.models.preprocessing_state import PreprocessingState
from orderpulse.models.preprocessing_transform import transform_preliminary_inputs


def make_state() -> PreprocessingState:
    return PreprocessingState(
        feature_names=("distance_km", "order_hour"),
        imputer_medians=(5.0, 12.0),
        scaler_means=(5.0, 12.0),
        scaler_scales=(2.0, 2.0),
        category_mappings={
            "restaurant_key": {"rest-a": 1},
            "zone_key": {"zone-a": 1},
        },
    )


def make_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "distance_km": [7.0, None],
            "order_hour": [14.0, 10.0],
            "restaurant_key": ["rest-a", "new-restaurant"],
            "zone_key": ["zone-a", None],
        }
    )


def test_transforms_and_uses_unknown_indices() -> None:
    prepared = transform_preliminary_inputs(make_features(), make_state())

    torch.testing.assert_close(
        prepared.dense[:, :2],
        torch.tensor([[1.0, 1.0], [0.0, -1.0]]),
    )
    assert torch.count_nonzero(prepared.dense[:, 2:]) == 0
    assert prepared.categories["restaurant"].tolist() == [1, 0]
    assert prepared.categories["zone"].tolist() == [1, 0]
    assert prepared.categories["rider"].tolist() == [0, 0]
    assert prepared.text_embedding.shape == (2, 384)
    assert not prepared.text_available.any()


def test_rejects_missing_feature_column() -> None:
    features = make_features().drop(columns=["distance_km"])

    with pytest.raises(ValueError, match="Missing required"):
        transform_preliminary_inputs(features, make_state())


def test_rejects_infinite_numeric_value() -> None:
    features = make_features()
    features.loc[0, "distance_km"] = float("inf")

    with pytest.raises(ValueError, match="infinity"):
        transform_preliminary_inputs(features, make_state())


def test_revalidates_mutated_category_mapping() -> None:
    state = make_state()
    state.category_mappings["zone_key"]["zone-a"] = 0

    with pytest.raises(ValueError, match="start at 1"):
        transform_preliminary_inputs(make_features(), state)
