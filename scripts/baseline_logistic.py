"""Evaluate a preliminary logistic regression SLA baseline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from orderpulse.data.splits import split_by_date
from scripts.baseline_linear import prepare_features


def main() -> None:
    """Fit on training data and report validation classification metrics."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)

    train = train.loc[train["sla_breach"].notna()].copy()
    validation = validation.loc[validation["sla_breach"].notna()].copy()

    x_train = prepare_features(train)
    x_validation = prepare_features(validation)
    y_train = train["sla_breach"].astype(int)
    y_validation = validation["sla_breach"].astype(int)

    categorical = ["restaurant_key", "zone_key"]
    numerical = [
        column for column in x_train.columns if column not in categorical
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("numbers", numeric_pipeline, numerical),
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
            ("classification", LogisticRegression(max_iter=2000)),
        ]
    )

    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_validation)[:, 1]
    predictions = probabilities >= 0.5

    average_precision = average_precision_score(y_validation, probabilities)
    f1 = f1_score(y_validation, predictions, zero_division=0)

    print("\n=== PROVISIONAL LOGISTIC BASELINE ===")
    print(f"Labelled training rows: {len(train):,}")
    print(f"Labelled validation rows: {len(validation):,}")
    print(f"Validation breach prevalence: {y_validation.mean():.2%}")
    print(f"Validation average precision: {average_precision:.4f}")
    print(f"Validation F1 at 0.5 threshold: {f1:.4f}")
    print(f"Predicted breaches at 0.5: {predictions.sum():,}")
    print("\nTest data was not evaluated. No model or data was saved.")
    print("Labels remain provisional pending duration-definition confirmation.")
    print("Probability calibration has not been evaluated.")


if __name__ == "__main__":
    main()