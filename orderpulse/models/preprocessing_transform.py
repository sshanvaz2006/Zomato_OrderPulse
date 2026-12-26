"""Preliminary transformation of feature rows into model inputs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from orderpulse.models.network import CATEGORY_ORDER
from orderpulse.models.preprocessing_state import PreprocessingState


@dataclass(frozen=True)
class PreparedInputs:
    """Model inputs without targets."""

    dense: torch.Tensor
    categories: dict[str, torch.Tensor]
    text_embedding: torch.Tensor
    text_available: torch.Tensor


def transform_preliminary_inputs(
    features: pd.DataFrame,
    state: PreprocessingState,
) -> PreparedInputs:
    """Transform rows using previously fitted preprocessing metadata.

    The caller must ensure that the state is trusted and the source features
    were available at prediction time. This function does not establish
    provenance or make predictions.
    """
    # Revalidate in case a mutable mapping was changed after construction.
    state = PreprocessingState.model_validate(state.model_dump())

    if features.empty:
        raise ValueError("At least one feature row is required")

    if not features.columns.is_unique:
        raise ValueError("Feature column names must be unique")

    required = set(state.feature_names) | {"restaurant_key", "zone_key"}
    missing = required - set(features.columns)

    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

    numeric = features.loc[:, list(state.feature_names)].apply(
        pd.to_numeric,
        errors="raise",
    )
    raw = numeric.to_numpy(dtype="float64", na_value=np.nan)

    if np.isinf(raw).any():
        raise ValueError("Numeric features must not contain infinity")

    filled = np.where(np.isnan(raw), np.asarray(state.imputer_medians), raw)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled = (
            (filled - np.asarray(state.scaler_means))
            / np.asarray(state.scaler_scales)
        ).astype("float32")

    if not np.isfinite(scaled).all():
        raise ValueError("Scaled numeric features must be finite")

    count = len(features)
    dense = torch.zeros((count, state.dense_width), dtype=torch.float32)
    dense[:, : len(state.feature_names)] = torch.from_numpy(scaled)

    categories = {
        name: torch.zeros(count, dtype=torch.long)
        for name in CATEGORY_ORDER
    }

    for source, destination in (
        ("restaurant_key", "restaurant"),
        ("zone_key", "zone"),
    ):
        indices = (
            features[source]
            .astype("string")
            .map(state.category_mappings[source])
            .fillna(0)
            .astype("int64")
            .to_numpy()
        )
        categories[destination] = torch.from_numpy(indices)

    return PreparedInputs(
        dense=dense,
        categories=categories,
        text_embedding=torch.zeros((count, state.text_width), dtype=torch.float32),
        text_available=torch.zeros(count, dtype=torch.bool),
    )
