"""Compare preliminary baselines with hypothetical source context fields."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from orderpulse.data.splits import split_by_date
from scripts.baseline_linear import prepare_features
from scripts.train_orderpulse_preliminary import labelled_rows

CONTEXT_COLUMNS = (
    "Weatherconditions",
    "Road_traffic_density",
    "Festival",
    "City",
)


def prepare_comparison_features(
    orders: pd.DataFrame,
    include_context: bool,
) -> pd.DataFrame:
    """Select baseline features and optionally add unverified context."""
    features = prepare_features(orders)

    if include_context:
        missing = [name for name in CONTEXT_COLUMNS if name not in orders.columns]
        if missing:
            raise ValueError(f"Missing context columns: {missing}")

        for name in CONTEXT_COLUMNS:
            features[name] = (
                orders[name].astype("string").str.strip().fillna("__MISSING__").astype(str)
            )

    return features


def make_preprocessor(features: pd.DataFrame, include_context: bool) -> ColumnTransformer:
    """Create training-fitted preprocessing for one baseline."""
    categorical = ["restaurant_key", "zone_key"]
    if include_context:
        categorical.extend(CONTEXT_COLUMNS)

    numerical = [name for name in features.columns if name not in categorical]
    return ColumnTransformer(
        transformers=[
            ("numbers", SimpleImputer(strategy="median"), numerical),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def main() -> None:
    """Compare two fixed LightGBM inputs on previously examined dates."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)
    train = labelled_rows(train)
    validation = labelled_rows(validation)

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())
    if len(unique_dates) < 7:
        raise ValueError("At least seven validation dates are required")

    later_dates = unique_dates[-2:]
    later = validation.loc[dates.isin(later_dates)].copy()
    y_train_delay = train["delay_min"].astype(float)
    y_train_breach = train["sla_breach"].astype(int)
    y_later_delay = later["delay_min"].astype(float)
    y_later_breach = later["sla_breach"].astype(int)

    if y_train_breach.nunique() != 2 or y_later_breach.nunique() != 2:
        raise ValueError("Training and later-check periods need both classes")

    print("=== PRELIMINARY CONTEXT BASELINE COMPARISON ===")
    print(f"Training rows: {len(train):,}")
    print(f"Later development dates: {later_dates[0]} to {later_dates[-1]}")
    print(f"Later development rows: {len(later):,}")
    print("Context availability at placement is unverified.")
    print("The later dates have been examined before; this is not independent.")

    for include_context in (False, True):
        label = "Existing inputs" if not include_context else "Inputs plus context"
        print(f"\nTraining {label}...", flush=True)

        x_train = prepare_comparison_features(train, include_context)
        x_later = prepare_comparison_features(later, include_context)

        regression = Pipeline(
            [
                ("preprocessing", make_preprocessor(x_train, include_context)),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=200,
                        random_state=42,
                        n_jobs=1,
                        verbosity=-1,
                    ),
                ),
            ]
        )
        classification = Pipeline(
            [
                ("preprocessing", make_preprocessor(x_train, include_context)),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=200,
                        random_state=42,
                        n_jobs=1,
                        verbosity=-1,
                    ),
                ),
            ]
        )

        regression.fit(x_train, y_train_delay)
        classification.fit(x_train, y_train_breach)

        predicted_delay = regression.predict(x_later)
        probability = classification.predict_proba(x_later)[:, 1]
        precision, recall, _ = precision_recall_curve(y_later_breach, probability)

        print(f"  MAE: {mean_absolute_error(y_later_delay, predicted_delay):.4f}")
        print(
            f"  RMSE: "
            f"{np.sqrt(mean_squared_error(y_later_delay, predicted_delay)):.4f}"
        )
        print(f"  Average precision: {average_precision_score(y_later_breach, probability):.4f}")
        print(f"  Trapezoidal PR-AUC: {auc(recall, precision):.4f}")
        print(
            "  F1 at uncalibrated 0.5: "
            f"{f1_score(y_later_breach, probability >= 0.5, zero_division=0):.4f}"
        )

    print("\nNo test model performance was evaluated.")
    print("No model or data was saved. Context fields are not approved features.")


if __name__ == "__main__":
    main()
