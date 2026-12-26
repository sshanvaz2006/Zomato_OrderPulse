"""Demonstrate preprocessing-state round trips using fictional data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from orderpulse.features.encoding import CategoryEncoder
from orderpulse.models.preprocessing_state import (
    PreprocessingState,
    load_preprocessing_state,
    save_preprocessing_state,
)


def main() -> None:
    """Fit on fictional training rows and check separate validation rows."""
    numeric_columns = ["distance_km", "order_hour"]

    training = pd.DataFrame(
        {
            "distance_km": [3.0, 5.0, np.nan, 9.0],
            "order_hour": [10.0, 12.0, 14.0, 16.0],
            "restaurant_key": ["rest-a", "rest-b", "rest-a", "rest-b"],
            "zone_key": ["zone-a", "zone-a", "zone-b", "zone-b"],
        }
    )
    validation = pd.DataFrame(
        {
            "distance_km": [np.nan, 7.0],
            "order_hour": [11.0, 15.0],
            "restaurant_key": ["rest-a", "new-restaurant"],
            "zone_key": ["zone-b", "zone-a"],
        }
    )

    # Fit each component on training rows only.
    imputer = SimpleImputer(strategy="median")
    training_imputed = imputer.fit_transform(training[numeric_columns])

    scaler = StandardScaler()
    scaler.fit(training_imputed)

    encoder = CategoryEncoder().fit(training)

    state = PreprocessingState(
        feature_names=tuple(numeric_columns),
        imputer_medians=tuple(float(value) for value in imputer.statistics_),
        scaler_means=tuple(float(value) for value in scaler.mean_),
        scaler_scales=tuple(float(value) for value in scaler.scale_),
        category_mappings={
            name: dict(mapping)
            for name, mapping in encoder.mappings.items()
        },
    )

    # Compare restored metadata with the original fitted components.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "preprocessing.json"
        save_preprocessing_state(state, path)
        restored = load_preprocessing_state(path)

        expected_numeric = scaler.transform(
            imputer.transform(validation[numeric_columns])
        )

        raw_numeric = validation[list(restored.feature_names)].to_numpy(
            dtype="float64"
        )
        filled = np.where(
            np.isnan(raw_numeric),
            np.asarray(restored.imputer_medians),
            raw_numeric,
        )
        restored_numeric = (
            filled - np.asarray(restored.scaler_means)
        ) / np.asarray(restored.scaler_scales)

        np.testing.assert_allclose(restored_numeric, expected_numeric)

        expected_categories = encoder.transform(validation)

        for column, mapping in restored.category_mappings.items():
            restored_indices = (
                validation[column]
                .astype("string")
                .map(mapping)
                .fillna(0)
                .astype("int64")
                .to_numpy()
            )

            np.testing.assert_array_equal(
                restored_indices,
                expected_categories[f"{column}_index"].to_numpy(),
            )

        unknown_index = (
            validation["restaurant_key"]
            .astype("string")
            .map(restored.category_mappings["restaurant_key"])
            .fillna(0)
            .astype("int64")
            .iloc[1]
        )

        print("=== FICTIONAL PREPROCESSING ROUND TRIP ===")
        print("Training rows:", len(training))
        print("Validation rows:", len(validation))
        print("Feature order:", list(restored.feature_names))
        print("Restored numeric values match fitted components: True")
        print("Restored category indices match fitted encoder: True")
        print("Unknown restaurant index:", int(unknown_index))

    print("Temporary JSON removed.")
    print("Fictional data only; no real preprocessing state saved.")


if __name__ == "__main__":
    main()
