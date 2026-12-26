"""Validated metadata for preliminary model preprocessing."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator


class PreprocessingState(BaseModel):
    """Describe preprocessing fitted on training data.

    The caller is responsible for ensuring the values actually came from
    training data. This metadata alone does not prove feature availability.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    format_version: Literal[1] = 1
    dense_width: Literal[32] = 32
    text_width: Literal[384] = 384

    feature_names: tuple[str, ...]
    imputer_medians: tuple[float, ...]
    scaler_means: tuple[float, ...]
    scaler_scales: tuple[float, ...]
    category_mappings: dict[str, dict[str, int]]

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        """Check feature lengths, scaling and category-index conventions."""
        count = len(self.feature_names)

        if count < 1 or count > self.dense_width:
            raise ValueError("Feature count must be between 1 and dense_width")

        if any(not name.strip() for name in self.feature_names):
            raise ValueError("Feature names must not be blank")

        if len(set(self.feature_names)) != count:
            raise ValueError("Feature names must be unique")

        if any(
            len(values) != count
            for values in (
                self.imputer_medians,
                self.scaler_means,
                self.scaler_scales,
            )
        ):
            raise ValueError("Preprocessing values must match the feature count")

        if any(scale <= 0 for scale in self.scaler_scales):
            raise ValueError("Scaler values must be positive")

        if set(self.category_mappings) != {"restaurant_key", "zone_key"}:
            raise ValueError("Restaurant and zone mappings are required")

        for mapping in self.category_mappings.values():
            if any(not key.strip() for key in mapping):
                raise ValueError("Category keys must not be blank")

            expected = set(range(1, len(mapping) + 1))
            if set(mapping.values()) != expected:
                raise ValueError("Category indices must be unique and start at 1")

        return self


def save_preprocessing_state(state: PreprocessingState, path: Path) -> None:
    """Write JSON without overwriting an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as handle:
        handle.write(state.model_dump_json(indent=2))
        handle.write("\n")


def load_preprocessing_state(path: Path) -> PreprocessingState:
    """Read and validate a saved JSON state."""
    return PreprocessingState.model_validate_json(
        path.read_text(encoding="utf-8")
    )
