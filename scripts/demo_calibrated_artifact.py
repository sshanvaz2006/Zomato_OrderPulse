"""Reload a preliminary model and score one fictional example."""

import json
import math
from pathlib import Path

import pandas as pd
import torch

from orderpulse.models.checkpoint import load_model_weights
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_state import (
    PreprocessingState,
    load_preprocessing_state,
)
from orderpulse.models.preprocessing_transform import transform_preliminary_inputs
from orderpulse.models.temperature import apply_temperature

ARTIFACT = Path("artifacts/models/preliminary_chronological_v1")


def load_preliminary_artifact(
    directory: Path,
) -> tuple[OrderPulseNet, PreprocessingState, float]:
    """Load a trusted local artifact and validate its basic configuration."""
    if (directory / "INCOMPLETE.txt").exists():
        raise ValueError("Artifact is marked incomplete")

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    calibration = json.loads(
        (directory / "calibration.json").read_text(encoding="utf-8")
    )
    state = load_preprocessing_state(directory / "preprocessing.json")

    if (
        config.get("status") != "preliminary_not_promoted"
        or config.get("model_class") != "OrderPulseNet"
        or config.get("test_evaluated") is not False
    ):
        raise ValueError("Unexpected preliminary model configuration")

    if (
        calibration.get("status") != "temperature_fitted_preliminary"
        or calibration.get("test_evaluated") is not False
        or calibration.get("threshold_is_not_action_authorization") is not True
    ):
        raise ValueError("Unexpected preliminary calibration configuration")

    if config.get("feature_names") != list(state.feature_names):
        raise ValueError("Feature names do not match preprocessing state")

    expected_vocab = {name: 1 for name in CATEGORY_ORDER}
    expected_vocab["restaurant"] = len(state.category_mappings["restaurant_key"]) + 1
    expected_vocab["zone"] = len(state.category_mappings["zone_key"]) + 1

    vocab_sizes = config.get("vocab_sizes")
    if not isinstance(vocab_sizes, dict) or vocab_sizes != expected_vocab:
        raise ValueError("Vocabulary sizes do not match preprocessing state")

    if any(type(value) is not int for value in vocab_sizes.values()):
        raise ValueError("Vocabulary sizes must be integers")

    raw_temperature = calibration.get("temperature")

    if (
        isinstance(raw_temperature, bool)
        or not isinstance(raw_temperature, int | float)
        or not math.isfinite(raw_temperature)
        or raw_temperature <= 0
    ):
        raise ValueError("Temperature must be positive and finite")

    model = OrderPulseNet(expected_vocab)
    load_model_weights(model, directory / "model.pt")

    return model, state, float(raw_temperature)


def score_fictional_example(
    model: OrderPulseNet,
    state: PreprocessingState,
    temperature: float,
) -> tuple[float, float]:
    """Score a fabricated input; do not use the result for an action."""
    hour = 19
    row = {
        "distance_km": 4.0,
        "promised_eta_min": 35.0,
        "order_hour": hour,
        "day_of_week": 1,
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "kitchen_load_30m": 1.0,
        "zone_order_count_60m": 4.0,
        "restaurant_key": "__FICTIONAL_UNSEEN_RESTAURANT__",
        "zone_key": "__FICTIONAL_UNSEEN_ZONE__",
    }

    if not set(state.feature_names).issubset(row):
        raise ValueError("Fictional example lacks a required feature")

    inputs = transform_preliminary_inputs(pd.DataFrame([row]), state)

    with torch.no_grad():
        delay, breach_logit = model(
            inputs.dense,
            inputs.categories,
            inputs.text_embedding,
            inputs.text_available,
        )

    delay_value = float(delay.item())
    probability = float(apply_temperature(breach_logit.numpy(), temperature)[0])

    if not math.isfinite(delay_value) or not 0 <= probability <= 1:
        raise ValueError("Model returned invalid fictional outputs")

    return delay_value, probability


def main() -> None:
    """Reload the local artifact and print a labelled fictional smoke test."""
    if not ARTIFACT.is_dir():
        raise FileNotFoundError(
            "Preliminary artifact not found; run its training script first"
        )

    model, state, temperature = load_preliminary_artifact(ARTIFACT)
    delay, probability = score_fictional_example(model, state, temperature)

    print("=== FICTIONAL PRELIMINARY MODEL SMOKE TEST ===")
    print("Input: fabricated order features and unseen category keys")
    print(f"Predicted delay: {delay:.4f} minutes")
    print(f"Temperature-scaled breach score: {probability:.4f}")
    print(f"Saved temperature: {temperature:.4f}")
    print("Development output only; calibration quality remains inadequate.")
    print("No API request, real order or resolution action was performed.")


if __name__ == "__main__":
    main()
