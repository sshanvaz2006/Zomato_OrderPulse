"""Compare preliminary class and loss weights on chronological periods."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from torch.utils.data import DataLoader

from orderpulse.data.splits import split_by_date
from orderpulse.evaluation.cost import (
    CostAssumptions,
    choose_cost_threshold,
    evaluate_threshold,
)
from orderpulse.models.calibration import expected_calibration_error
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.temperature import apply_temperature, fit_temperature
from orderpulse.models.trainer import Trainer
from scripts.baseline_linear import prepare_features
from scripts.train_orderpulse_preliminary import labelled_rows, make_dataset

SOURCE = Path("data/processed/orders_interim.parquet")
REPORT = Path("reports/huber_calibrated_sweep_preliminary.md")
RESULTS = Path("reports/huber_calibrated_sweep_preliminary.json")

# Name, multiplier on training class ratio, classification-loss weight.
EXPERIMENTS = (
    ("Huber delta=2", 1.0, 5.0, 2.0),
    ("Huber delta=5", 1.0, 5.0, 5.0),
    ("Huber delta=8", 1.0, 5.0, 8.0),
    ("Huber delta=12", 1.0, 5.0, 12.0),
    ("MSE", 1.0, 5.0, None),
    ("Huber delta=12, ratio x0.5, lambda 1", 0.5, 1.0, 12.0),
)


def probabilities_to_logits(probabilities: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Convert valid probabilities to bounded logits for temperature scaling."""
    values = np.asarray(probabilities, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Probabilities must be a non-empty one-dimensional array")

    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite and between 0 and 1")

    clipped = np.clip(values, 1e-7, 1.0 - 1e-7)
    return np.asarray(np.log(clipped) - np.log1p(-clipped), dtype=np.float64)


def predict(
    model: OrderPulseNet,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    """Return delay predictions and breach logits for a fixed period."""
    delay_parts: list[torch.Tensor] = []
    logit_parts: list[torch.Tensor] = []
    model.eval()

    with torch.no_grad():
        for batch in loader:
            delay, logit = model(
                batch["dense"],
                batch["categories"],
                batch["text_embedding"],
                batch["text_available"],
            )
            delay_parts.append(delay)
            logit_parts.append(logit)

    return torch.cat(delay_parts).numpy(), torch.cat(logit_parts).numpy()


def evaluate_candidate(
    name: str,
    later_delay: np.ndarray,
    calibration_logits: np.ndarray,
    threshold_logits: np.ndarray,
    later_logits: np.ndarray,
    calibration_labels: np.ndarray,
    threshold_labels: np.ndarray,
    later_labels: np.ndarray,
    later_actual_delay: np.ndarray,
    details: dict[str, object],
) -> dict[str, object]:
    """Fit temperature, select a simulated threshold and score later data."""
    temperature = fit_temperature(calibration_logits, calibration_labels)

    threshold_probabilities = apply_temperature(threshold_logits, temperature)
    uncalibrated = apply_temperature(later_logits, 1.0)
    calibrated = apply_temperature(later_logits, temperature)

    costs = CostAssumptions()
    selected = choose_cost_threshold(
        threshold_labels,
        threshold_probabilities,
        costs,
    )
    checked = evaluate_threshold(
        later_labels,
        calibrated,
        selected.threshold,
        costs,
    )

    precision, recall, _ = precision_recall_curve(later_labels, calibrated)
    predicted_breach = calibrated >= selected.threshold

    return {
        "model": name,
        "details": details,
        "temperature": float(temperature),
        "threshold_selected_earlier": float(selected.threshold),
        "later_mae_min": float(
            mean_absolute_error(later_actual_delay, later_delay)
        ),
        "later_rmse_min": float(
            np.sqrt(mean_squared_error(later_actual_delay, later_delay))
        ),
        "later_average_precision": float(
            average_precision_score(later_labels, calibrated)
        ),
        "later_trapezoidal_pr_auc": float(auc(recall, precision)),
        "later_f1_at_selected_threshold": float(
            f1_score(later_labels, predicted_breach, zero_division=0)
        ),
        "later_nll_before": float(log_loss(later_labels, uncalibrated)),
        "later_nll_after": float(log_loss(later_labels, calibrated)),
        "later_ece_before": float(
            expected_calibration_error(uncalibrated, later_labels)
        ),
        "later_ece_after": float(
            expected_calibration_error(calibrated, later_labels)
        ),
        "threshold_selection_cost": asdict(selected),
        "later_simulated_cost": asdict(checked),
    }


def make_preprocessor(
    numeric: list[str],
    categorical: list[str],
) -> ColumnTransformer:
    """Create a fresh training-fitted baseline preprocessor."""
    return ColumnTransformer(
        transformers=[
            ("numbers", SimpleImputer(strategy="median"), numeric),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ]
    )


def main() -> None:
    """Run a fixed validation-only development comparison."""
    if not SOURCE.is_file():
        raise FileNotFoundError("Interim orders file was not found")

    if REPORT.exists() or RESULTS.exists():
        raise FileExistsError("A sweep output exists; refusing to overwrite")

    torch.set_num_threads(4)
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()

    orders = pd.read_parquet(SOURCE)
    train, validation, _, _ = split_by_date(orders)
    train = labelled_rows(train)
    validation = labelled_rows(validation)

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())

    if train.empty or len(unique_dates) < 7:
        raise ValueError("Training data and seven validation dates are required")

    date_groups = {
        "model_selection": unique_dates[:2],
        "calibration": unique_dates[2:4],
        "threshold_selection": unique_dates[4:5],
        "later_check": unique_dates[5:],
    }
    groups = {
        name: validation.loc[dates.isin(group_dates)].copy()
        for name, group_dates in date_groups.items()
    }

    for name, rows in groups.items():
        labels = rows["sla_breach"].astype(int)
        if rows.empty or labels.nunique() != 2:
            raise ValueError(f"{name} must contain both SLA classes")

    state = fit_preprocessing_state(train)
    train_data = make_dataset(train, state)
    group_data = {
        name: make_dataset(rows, state)
        for name, rows in groups.items()
    }
    loaders = {
        name: DataLoader(data, batch_size=256, shuffle=False)
        for name, data in group_data.items()
    }

    positives = int(train_data.breach_target.sum().item())
    negatives = len(train_data) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both classes")

    base_weight = negatives / positives
    calibration_labels = group_data["calibration"].breach_target.numpy()
    threshold_labels = group_data["threshold_selection"].breach_target.numpy()
    later_labels = group_data["later_check"].breach_target.numpy()
    later_actual_delay = group_data["later_check"].delay_target.numpy()

    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = len(state.category_mappings["restaurant_key"]) + 1
    vocab_sizes["zone"] = len(state.category_mappings["zone_key"]) + 1

    results: list[dict[str, object]] = []

    for index, (name, multiplier, classification_weight, delta) in enumerate(
        EXPERIMENTS,
        start=1,
    ):
        print(f"[{index}/{len(EXPERIMENTS)}] Training {name}...", flush=True)
        torch.manual_seed(42)

        model = OrderPulseNet(vocab_sizes)
        train_loader = DataLoader(
            train_data,
            batch_size=256,
            shuffle=True,
            drop_last=len(train_data) % 256 == 1,
            generator=torch.Generator().manual_seed(42),
        )
        trainer = Trainer(
            model,
            positive_weight=base_weight * multiplier,
            classification_weight=classification_weight,
            max_epochs=3,
            patience=5,
        )
        trainer.delay_loss = (
            torch.nn.MSELoss()
            if delta is None
            else torch.nn.HuberLoss(delta=delta)
        )

        training_result = trainer.fit(train_loader, loaders["model_selection"])
        _, calibration_logits = predict(model, loaders["calibration"])
        _, threshold_logits = predict(model, loaders["threshold_selection"])
        later_delay, later_logits = predict(model, loaders["later_check"])

        result = evaluate_candidate(
            name=name,
            later_delay=later_delay,
            calibration_logits=calibration_logits,
            threshold_logits=threshold_logits,
            later_logits=later_logits,
            calibration_labels=calibration_labels,
            threshold_labels=threshold_labels,
            later_labels=later_labels,
            later_actual_delay=later_actual_delay,
            details={
                "huber_delta": delta,
                "positive_weight_multiplier": multiplier,
                "positive_weight": base_weight * multiplier,
                "classification_weight": classification_weight,
                "best_epoch": training_result.best_epoch,
            },
        )
        results.append(result)

        print(
            f"  Later MAE: {result['later_mae_min']:.4f}; "
            f"PR-AUC: {result['later_trapezoidal_pr_auc']:.4f}; "
            f"ECE after: {result['later_ece_after']:.4f}",
            flush=True,
        )

    print("Training same-split LightGBM regression and classification...", flush=True)

    x_train = prepare_features(train)
    x_calibration = prepare_features(groups["calibration"])
    x_threshold = prepare_features(groups["threshold_selection"])
    x_later = prepare_features(groups["later_check"])

    categorical = ["restaurant_key", "zone_key"]
    numeric = [column for column in x_train.columns if column not in categorical]

    regression = Pipeline(
        steps=[
            ("preprocessing", make_preprocessor(numeric, categorical)),
            (
                "regression",
                LGBMRegressor(n_estimators=200, random_state=42, verbosity=-1),
            ),
        ]
    )
    classification = Pipeline(
        steps=[
            ("preprocessing", make_preprocessor(numeric, categorical)),
            (
                "classification",
                LGBMClassifier(n_estimators=200, random_state=42, verbosity=-1),
            ),
        ]
    )

    regression.fit(x_train, train["delay_min"].astype(float))
    classification.fit(x_train, train["sla_breach"].astype(int))

    baseline_result = evaluate_candidate(
        name="LightGBM baseline",
        later_delay=regression.predict(x_later),
        calibration_logits=probabilities_to_logits(
            classification.predict_proba(x_calibration)[:, 1]
        ),
        threshold_logits=probabilities_to_logits(
            classification.predict_proba(x_threshold)[:, 1]
        ),
        later_logits=probabilities_to_logits(
            classification.predict_proba(x_later)[:, 1]
        ),
        calibration_labels=calibration_labels,
        threshold_labels=threshold_labels,
        later_labels=later_labels,
        later_actual_delay=later_actual_delay,
        details={
            "regression_estimators": 200,
            "classification_estimators": 200,
            "probability_clip": 1e-7,
        },
    )
    results.append(baseline_result)

    periods = {
        name: {
            "start_date": str(group_dates[0]),
            "end_date": str(group_dates[-1]),
            "rows": len(groups[name]),
            "breaches": int(groups[name]["sla_breach"].sum()),
        }
        for name, group_dates in date_groups.items()
    }

    payload = {
        "status": "preliminary_validation_only",
        "source_sha256": source_hash,
        "seed": 42,
        "training_rows": len(train),
        "training_class_ratio": base_weight,
        "periods": periods,
        "loss_candidates": [2.0, 5.0, 8.0, 12.0, None],
        "same_validation_periods_previously_examined": True,
        "later_check_previously_examined": True,
        "test_model_performance_evaluated": False,
        "labels_and_feature_provenance_provisional": True,
        "cost_assumptions": asdict(CostAssumptions()),
        "results": results,
    }

    lines = [
        "# Preliminary Calibrated Huber and MSE Sweep",
        "",
        "## Scope",
        "",
        "Development-only comparison using provisional labels. This repeats",
        "the Huber and MSE configurations with calibration and F1 reporting.",
        "All validation periods were examined before and are not independent.",
        "No model performance was evaluated on the test split.",
        "",
        f"- Training rows: {len(train)}.",
        f"- Training negative/positive ratio: {base_weight:.4f}.",
        "- Up to three epochs per neural configuration.",
        "- Temperature fitted on the calibration period.",
        "- Simulated cost threshold selected on the threshold period.",
        "- Metrics below use the later development-check period.",
        "- LightGBM uses separate regression and classification models.",
        "- LightGBM probabilities were clipped at 1e-7 before conversion",
        "  to logits for temperature scaling.",
        "",
        "## Later development-check results",
        "",
        "| Model | MAE | RMSE | AP | PR-AUC | F1 at selected threshold | ECE after |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for result in results:
        lines.append(
            f"| {result['model']} | {result['later_mae_min']:.4f} | "
            f"{result['later_rmse_min']:.4f} | "
            f"{result['later_average_precision']:.4f} | "
            f"{result['later_trapezoidal_pr_auc']:.4f} | "
            f"{result['later_f1_at_selected_threshold']:.4f} | "
            f"{result['later_ece_after']:.4f} |"
        )

    lines.extend(
        [
            "",
            "Average precision and trapezoidal PR-AUC are distinct measures.",
            "Cost assumptions are simulated; no action or credit was issued.",
            "The JSON results contain temperatures, thresholds, NLL, ECE",
            "before/after and simulated costs. No model was saved or promoted.",
            "",
            "The PRD's complete ten-run experiment table and independent",
            "evaluation remain unfinished.",
            "",
        ]
    )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    try:
        with REPORT.open("x", encoding="utf-8") as handle:
            created.append(REPORT)
            handle.write("\n".join(lines))

        with RESULTS.open("x", encoding="utf-8") as handle:
            created.append(RESULTS)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    print("\nPRELIMINARY CALIBRATED HUBER SWEEP COMPLETE")
    print("Report:", REPORT)
    print("Results:", RESULTS)
    print("No final test-set model evaluation was performed.")


if __name__ == "__main__":
    main()
