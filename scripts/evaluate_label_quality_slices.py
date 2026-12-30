"""Inspect preliminary classifier results by duration-quality group."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from orderpulse.data.label_quality import add_duration_quality_flags
from orderpulse.data.splits import split_by_date
from scripts.baseline_linear import prepare_features
from scripts.compare_context_baselines import make_preprocessor
from scripts.compare_sigmoid_calibration import (
    logit_feature,
    metrics,
    select_f1_threshold,
)
from scripts.train_orderpulse_preliminary import labelled_rows

SOURCE = Path("data/processed/orders_interim.parquet")
OUTPUT = Path("reports/label_quality_slices_development.json")

QUALITY_GROUPS = (
    "NO_TIMING_CONFLICT_DETECTED",
    "PICKUP_EQUALS_ASSUMED_DELIVERY",
    "PICKUP_AFTER_ASSUMED_DELIVERY",
    "UNASSESSED",
)


def summarize_slices(
    labels: np.ndarray,
    probabilities: np.ndarray,
    quality_flags: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Report descriptive metrics on the full sample and each quality group."""
    if not (len(labels) == len(probabilities) == len(quality_flags)):
        raise ValueError("Labels, probabilities and flags must have equal lengths")

    results: dict[str, object] = {}

    for name in ("ALL_ROWS", *QUALITY_GROUPS):
        mask = (
            np.ones(len(labels), dtype=bool)
            if name == "ALL_ROWS"
            else quality_flags == name
        )
        group_labels = labels[mask]
        group_probabilities = probabilities[mask]

        group_metrics = None
        if len(group_labels) and np.unique(group_labels).size == 2:
            group_metrics = metrics(
                group_labels,
                group_probabilities,
                threshold,
            )

        results[name] = {
            "rows": len(group_labels),
            "breaches": int(group_labels.sum()),
            "metrics": group_metrics,
        }

    return results


def main() -> None:
    """Train on training rows, then inspect previously examined validation rows."""
    if OUTPUT.exists():
        raise FileExistsError("Report exists; refusing to overwrite")

    orders = pd.read_parquet(SOURCE)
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

    # Quality flags are deliberately not added to these model inputs.
    print("Training the standard preliminary classifier...", flush=True)
    model = Pipeline(
        [
            ("preprocessing", make_preprocessor(x_train, include_context=False)),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=1,
                    verbosity=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    raw = {
        name: model.predict_proba(group_features)[:, 1]
        for name, group_features in features.items()
    }

    calibrator = LogisticRegression(C=1e6, random_state=42, max_iter=1000)
    calibrator.fit(
        logit_feature(raw["calibration"]),
        labels["calibration"],
    )

    calibrated = {
        name: calibrator.predict_proba(logit_feature(values))[:, 1]
        for name, values in raw.items()
    }

    threshold = select_f1_threshold(
        labels["threshold_selection"],
        calibrated["threshold_selection"],
    )

    # Add flags only after predictions have been made.
    flagged_later = add_duration_quality_flags(groups["later_check"])
    flags = flagged_later["duration_assumption_quality"].to_numpy()

    report = {
        "scope": "previously examined validation dates; not independent",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "training_rows": len(train),
        "periods": {
            name: {
                "first_date": str(group_dates[0]),
                "last_date": str(group_dates[-1]),
                "rows": len(groups[name]),
            }
            for name, group_dates in date_groups.items()
        },
        "quality_flags_used_as_model_inputs": False,
        "later_check_slices": summarize_slices(
            labels["later_check"],
            calibrated["later_check"],
            flags,
            threshold,
        ),
        "limitations": (
            "Quality groups use post-placement pickup information for "
            "retrospective analysis only. Duration meaning is unconfirmed. "
            "Small groups and repeated validation use limit interpretation. "
            "No reserved-test performance or model promotion is established."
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
