"""Tests for the preliminary artifact reload smoke demo."""

import json
import math
from pathlib import Path

import pytest

from orderpulse.models.checkpoint import save_model_weights
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_state import (
    PreprocessingState,
    save_preprocessing_state,
)
from scripts.demo_calibrated_artifact import (
    load_preliminary_artifact,
    score_fictional_example,
)


@pytest.fixture
def fictional_artifact(tmp_path: Path) -> Path:
    """Build a small trusted artifact entirely from fictional values."""
    state = PreprocessingState(
        feature_names=("distance_km",),
        imputer_medians=(4.0,),
        scaler_means=(4.0,),
        scaler_scales=(1.0,),
        category_mappings={
            "restaurant_key": {"fictional-restaurant": 1},
            "zone_key": {"fictional-zone": 1},
        },
    )
    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = 2
    vocab_sizes["zone"] = 2

    model = OrderPulseNet(vocab_sizes)
    save_model_weights(model, tmp_path / "model.pt")
    save_preprocessing_state(state, tmp_path / "preprocessing.json")

    config = {
        "status": "preliminary_not_promoted",
        "model_class": "OrderPulseNet",
        "test_evaluated": False,
        "feature_names": ["distance_km"],
        "vocab_sizes": vocab_sizes,
    }
    calibration = {
        "status": "temperature_fitted_preliminary",
        "test_evaluated": False,
        "threshold_is_not_action_authorization": True,
        "temperature": 1.5,
    }
    (tmp_path / "config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    (tmp_path / "calibration.json").write_text(
        json.dumps(calibration),
        encoding="utf-8",
    )
    return tmp_path


def test_fictional_artifact_loads_and_scores(fictional_artifact: Path) -> None:
    model, state, temperature = load_preliminary_artifact(fictional_artifact)
    delay, probability = score_fictional_example(model, state, temperature)

    assert math.isfinite(delay)
    assert 0 <= probability <= 1
    assert temperature == 1.5


def test_incomplete_artifact_is_rejected(fictional_artifact: Path) -> None:
    (fictional_artifact / "INCOMPLETE.txt").write_text(
        "Incomplete",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="incomplete"):
        load_preliminary_artifact(fictional_artifact)


def test_mismatched_vocabulary_is_rejected(fictional_artifact: Path) -> None:
    path = fictional_artifact / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["vocab_sizes"]["restaurant"] = 99
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="Vocabulary"):
        load_preliminary_artifact(fictional_artifact)


def test_invalid_temperature_is_rejected(fictional_artifact: Path) -> None:
    path = fictional_artifact / "calibration.json"
    calibration = json.loads(path.read_text(encoding="utf-8"))
    calibration["temperature"] = 0
    path.write_text(json.dumps(calibration), encoding="utf-8")

    with pytest.raises(ValueError, match="Temperature"):
        load_preliminary_artifact(fictional_artifact)
