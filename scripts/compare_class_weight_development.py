"""Compare class weighting on previously examined development dates."""

import json
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from orderpulse.data.splits import split_by_date
from scripts.baseline_linear import prepare_features
from scripts.compare_context_baselines import make_preprocessor
from scripts.compare_sigmoid_calibration import (
    logit_feature,
    metrics,
    select_f1_threshold,
)
from scripts.train_orderpulse_preliminary import labelled_rows

OUTPUT = Path("reports/class_weight_comparison_development.json")


def main() -> None:
    """Compare two fixed settings without using the reserved test split."""
    if OUTPUT.exists():
        raise FileExistsError("Report already exists; refusing to overwrite")

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)
    train = labelled_rows(train)
    validation = labelled_rows(validation)

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())

    if len(unique_dates) < 7:
        raise ValueError("At least seven validation dates are required")

    date_groups = {
        "calibration": unique_dates[2:4],
        "threshold_selection": unique_dates[4:5],
        "later_check": unique_dates[5:],
    }
    groups = {
        name: validation.loc[dates.isin(group_dates)].copy()
        for name, group_dates in date_groups.items()
    }

    for name, rows in {"train": train, **groups}.items():
        if rows.empty or rows["sla_breach"].nunique() != 2:
            raise ValueError(f"{name} requires both breach classes")

    x_train = prepare_features(train)
    y_train = train["sla_breach"].astype(int).to_numpy()
    features = {
        name: prepare_features(rows)
        for name, rows in groups.items()
    }
    labels = {
        name: rows["sla_breach"].astype(int).to_numpy()
        for name, rows in groups.items()
    }

    results = {}

    for name, class_weight in (
        ("standard", None),
        ("balanced", "balanced"),
    ):
        print(f"Training {name} classifier...", flush=True)

        model = Pipeline(
            [
                ("preprocessing", make_preprocessor(x_train, include_context=False)),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=200,
                        class_weight=class_weight,
                        random_state=42,
                        n_jobs=1,
                        verbosity=-1,
                    ),
                ),
            ]
        )
        model.fit(x_train, y_train)

        raw = {
            group: model.predict_proba(group_features)[:, 1]
            for group, group_features in features.items()
        }

        calibrator = LogisticRegression(
            C=1e6,
            random_state=42,
            max_iter=1000,
        )
        calibrator.fit(
            logit_feature(raw["calibration"]),
            labels["calibration"],
        )

        calibrated = {
            group: calibrator.predict_proba(logit_feature(values))[:, 1]
            for group, values in raw.items()
        }

        threshold = select_f1_threshold(
            labels["threshold_selection"],
            calibrated["threshold_selection"],
        )

        results[name] = metrics(
            labels["later_check"],
            calibrated["later_check"],
            threshold,
        )

    report = {
        "scope": "previously examined development dates; not independent",
        "training_rows": len(train),
        "training_breaches": int(y_train.sum()),
        "periods": {
            name: {
                "first_date": str(group_dates[0]),
                "last_date": str(group_dates[-1]),
                "rows": len(groups[name]),
                "breaches": int(labels[name].sum()),
            }
            for name, group_dates in date_groups.items()
        },
        "later_check_calibrated_results": results,
        "limitations": (
            "Provisional labels and unverified feature availability. "
            "Validation dates have been examined before. No reserved-test "
            "performance, model promotion, or real-order use is established."
        ),
    }

    with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(json.dumps(report, indent=2))
    print("Saved:", OUTPUT)
    print("No model was saved or promoted.")


if __name__ == "__main__":
    main()
