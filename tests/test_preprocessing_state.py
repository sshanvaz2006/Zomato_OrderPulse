"""Tests for preliminary preprocessing-state metadata."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from orderpulse.models.preprocessing_state import (
    PreprocessingState,
    load_preprocessing_state,
    save_preprocessing_state,
)


def make_state() -> PreprocessingState:
    """Return fictional preprocessing values."""
    return PreprocessingState(
        feature_names=("distance_km", "order_hour"),
        imputer_medians=(5.0, 12.0),
        scaler_means=(5.5, 12.5),
        scaler_scales=(2.0, 3.0),
        category_mappings={
            "restaurant_key": {"restaurant-a": 1, "restaurant-b": 2},
            "zone_key": {"zone-a": 1},
        },
    )


def test_json_round_trip(tmp_path: Path) -> None:
    state = make_state()
    path = tmp_path / "preprocessing.json"

    save_preprocessing_state(state, path)
    restored = load_preprocessing_state(path)

    assert restored == state
    assert restored.feature_names == ("distance_km", "order_hour")
    assert restored.category_mappings["restaurant_key"]["restaurant-a"] == 1


def test_refuses_to_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "preprocessing.json"
    save_preprocessing_state(make_state(), path)

    with pytest.raises(FileExistsError):
        save_preprocessing_state(make_state(), path)


def test_rejects_mismatched_feature_values() -> None:
    data = make_state().model_dump()
    data["imputer_medians"] = (5.0,)

    with pytest.raises(ValidationError, match="feature count"):
        PreprocessingState.model_validate(data)


def test_rejects_zero_scale() -> None:
    data = make_state().model_dump()
    data["scaler_scales"] = (2.0, 0.0)

    with pytest.raises(ValidationError, match="positive"):
        PreprocessingState.model_validate(data)


def test_rejects_duplicate_category_indices() -> None:
    data = make_state().model_dump()
    data["category_mappings"] = {
        "restaurant_key": {"restaurant-a": 1, "restaurant-b": 1},
        "zone_key": {"zone-a": 1},
    }

    with pytest.raises(ValidationError, match="unique and start at 1"):
        PreprocessingState.model_validate(data)


def test_rejects_nonfinite_values() -> None:
    data = make_state().model_dump()
    data["scaler_means"] = (float("nan"), 12.5)

    with pytest.raises(ValidationError):
        PreprocessingState.model_validate(data)
