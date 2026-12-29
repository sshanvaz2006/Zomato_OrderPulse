"""Compare raw and sigmoid-calibrated preliminary risk probabilities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline

from orderpulse.data.splits import split_by_date
from orderpulse.models.calibration import expected_calibration_error
from scripts.baseline_linear import prepare_features
from scripts.compare_context_baselines import make_preprocessor
from scripts.train_orderpulse_preliminary import labelled_rows


def logit_feature(probabilities: np.ndarray) -> np.ndarray:
    """Convert probabilities to a finite single-column logit feature."""
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def select_f1_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Select an F1 threshold on the supplied selection period only."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)

    if len(thresholds) == 0:
        raise ValueError("No candidate thresholds")

    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(scores))])


def metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Measure a fixed probability and threshold on one period."""
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "ece": float(expected_calibration_error(probabilities, labels)),
        "selected_threshold": float(threshold),
        "f1_at_selected_threshold": float(
            f1_score(labels, probabilities >= threshold, zero_division=0)
        ),
    }


def main() -> None:
    """Run the fixed experiment on previously examined validation dates."""
    output = Path("reports/lightgbm_sigmoid_calibration_development.json")
    if output.exists():
        raise FileExistsError("Report exists; refusing to overwrite")

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)
    train = labelled_rows(train)
    validation = labelled_rows(validation)

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())

    if len(unique_dates) < 7:
        raise ValueError("At least seven labelled validation dates are required")

    # These periods have been used in earlier development experiments.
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
            raise ValueError(f"{name} needs both breach classes")

    x_train = prepare_features(train)
    y_train = train["sla_breach"].astype(int).to_numpy()

    baseline = Pipeline(
        [
            ("preprocessing", make_preprocessor(x_train, include_context=False)),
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

    print("Training preliminary LightGBM classifier...", flush=True)
    baseline.fit(x_train, y_train)

    probabilities = {
        name: baseline.predict_proba(prepare_features(rows))[:, 1]
        for name, rows in groups.items()
    }
    labels = {
        name: rows["sla_breach"].astype(int).to_numpy()
        for name, rows in groups.items()
    }

    calibrator = LogisticRegression(C=1e6, random_state=42, max_iter=1000)
    calibrator.fit(
        logit_feature(probabilities["calibration"]),
        labels["calibration"],
    )

    calibrated = {
        name: calibrator.predict_proba(logit_feature(values))[:, 1]
        for name, values in probabilities.items()
    }

    raw_threshold = select_f1_threshold(
        labels["threshold_selection"],
        probabilities["threshold_selection"],
    )
    calibrated_threshold = select_f1_threshold(
        labels["threshold_selection"],
        calibrated["threshold_selection"],
    )

    report = {
        "scope": "preliminary development experiment; not independent",
        "train_rows": len(train),
        "train_breaches": int(y_train.sum()),
        "periods": {
            name: {
                "first_date": str(date_groups[name][0]),
                "last_date": str(date_groups[name][-1]),
                "rows": len(groups[name]),
                "breaches": int(labels[name].sum()),
            }
            for name in date_groups
        },
        "later_check_raw": metrics(
            labels["later_check"],
            probabilities["later_check"],
            raw_threshold,
        ),
        "later_check_sigmoid_calibrated": metrics(
            labels["later_check"],
            calibrated["later_check"],
            calibrated_threshold,
        ),
        "limitations": (
            "Previously examined validation dates; provisional labels and "
            "unverified feature availability. No reserved test evaluation, "
            "model promotion, real-order use, or policy decision."
        ),
    }

    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(json.dumps(report, indent=2))
    print(f"\nSaved: {output}")
    print("No model artifact was saved or promoted.")


if __name__ == "__main__":
    main()
