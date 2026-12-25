"""Evaluate a preliminary linear regression baseline."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from orderpulse.data.splits import split_by_date
from orderpulse.features.model_inputs import select_candidate_features


def prepare_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Select candidate features and standardise missing categories."""
    features = select_candidate_features(orders)

    for column in ["restaurant_key", "zone_key"]:
        features[column] = (
            features[column].astype("string").fillna("__MISSING__").astype(str)
        )

    return features


def main() -> None:
    """Fit on training data and report validation errors."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)

    # Exclude rows without a delay label from this evaluation.
    train = train.loc[train["delay_min"].notna()].copy()
    validation = validation.loc[validation["delay_min"].notna()].copy()

    x_train = prepare_features(train)
    x_validation = prepare_features(validation)
    y_train = train["delay_min"].astype(float)
    y_validation = validation["delay_min"].astype(float)

    categorical = ["restaurant_key", "zone_key"]
    numerical = [
        column for column in x_train.columns if column not in categorical
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            ("numbers", SimpleImputer(strategy="median"), numerical),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regression", LinearRegression()),
        ]
    )

    # Both preprocessing and model fitting learn from training data only.
    model.fit(x_train, y_train)
    predictions = model.predict(x_validation)

    mae = mean_absolute_error(y_validation, predictions)
    rmse = np.sqrt(mean_squared_error(y_validation, predictions))

    print("\n=== PROVISIONAL LINEAR BASELINE ===")
    print(f"Labelled training rows: {len(train):,}")
    print(f"Labelled validation rows: {len(validation):,}")
    print(f"Validation MAE (min): {mae:.2f}")
    print(f"Validation RMSE (min): {rmse:.2f}")
    print("\nTest data was not evaluated. No model or data was saved.")
    print("Labels remain provisional pending duration-definition confirmation.")


if __name__ == "__main__":
    main()