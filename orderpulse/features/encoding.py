"""Training-only category encoding for preliminary model features."""

import pandas as pd

CATEGORY_COLUMNS = ["restaurant_key", "zone_key"]


class CategoryEncoder:
    """Encode known categories as positive integers and unknowns as zero."""

    def __init__(self) -> None:
        """Create an encoder that has not yet been fitted."""
        self.mappings: dict[str, dict[str, int]] = {}
        self.is_fitted = False

    def fit(self, training_features: pd.DataFrame) -> "CategoryEncoder":
        """Learn category mappings from training data only."""
        missing_columns = [
            column for column in CATEGORY_COLUMNS if column not in training_features.columns
        ]

        if missing_columns:
            raise ValueError(f"Missing category columns: {missing_columns}")

        if training_features.empty:
            raise ValueError("Training data must contain at least one row.")

        mappings: dict[str, dict[str, int]] = {}

        for column in CATEGORY_COLUMNS:
            values = training_features[column].astype("string")

            # Sorting makes the mapping repeatable for the same training data.
            categories = sorted(values.dropna().unique().tolist())

            # Index 0 is reserved for unknown or missing categories.
            mappings[column] = {
                category: index for index, category in enumerate(categories, start=1)
            }

        self.mappings = mappings
        self.is_fitted = True

        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Encode categories using the fitted training mappings."""
        if not self.is_fitted:
            raise RuntimeError("Fit the encoder on training data first.")

        missing_columns = [column for column in CATEGORY_COLUMNS if column not in features.columns]

        if missing_columns:
            raise ValueError(f"Missing category columns: {missing_columns}")

        encoded = pd.DataFrame(index=features.index)

        for column in CATEGORY_COLUMNS:
            values = features[column].astype("string")

            encoded[f"{column}_index"] = values.map(self.mappings[column]).fillna(0).astype("int64")

        return encoded
