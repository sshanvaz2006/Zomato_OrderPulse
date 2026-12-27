"""Compare preliminary regression losses on chronological validation data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from torch.utils.data import DataLoader

from orderpulse.data.splits import split_by_date
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.trainer import Trainer
from scripts.baseline_linear import prepare_features
from scripts.train_orderpulse_preliminary import labelled_rows, make_dataset

SOURCE = Path("data/processed/orders_interim.parquet")
REPORT = Path("reports/huber_sweep_preliminary.md")
RESULTS = Path("reports/huber_sweep_preliminary.json")

EXPERIMENTS: tuple[tuple[str, float | None], ...] = (
    ("Huber delta=2", 2.0),
    ("Huber delta=5", 5.0),
    ("Huber delta=8", 8.0),
    ("Huber delta=12", 12.0),
    ("MSE", None),
)


def regression_summary(
    actual: npt.ArrayLike,
    predicted: npt.ArrayLike,
    mask: npt.ArrayLike,
) -> dict[str, int | float | None]:
    """Calculate MAE and RMSE for a labelled development slice."""
    actual_values = np.asarray(actual, dtype=np.float64)
    predicted_values = np.asarray(predicted, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)

    if (
        actual_values.ndim != 1
        or predicted_values.shape != actual_values.shape
        or selected.shape != actual_values.shape
    ):
        raise ValueError("Actual values, predictions and mask must align")

    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Actual values and predictions must be finite")

    count = int(selected.sum())

    if count == 0:
        return {"count": 0, "mae": None, "rmse": None}

    errors = predicted_values[selected] - actual_values[selected]

    return {
        "count": count,
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def format_value(value: float | None) -> str:
    """Format an optional metric for the report."""
    return "N/A" if value is None else f"{value:.4f}"


def main() -> None:
    """Run a fixed, preliminary validation-only comparison."""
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
        raise ValueError("The experiment needs training data and seven validation dates")

    selection_dates = unique_dates[:2]
    tuning_dates = unique_dates[2:]

    selection = validation.loc[dates.isin(selection_dates)].copy()
    tuning = validation.loc[dates.isin(tuning_dates)].copy()

    if selection.empty or tuning.empty:
        raise ValueError("Validation periods must not be empty")

    state = fit_preprocessing_state(train)
    train_data = make_dataset(train, state)
    selection_data = make_dataset(selection, state)
    tuning_data = make_dataset(tuning, state)

    positives = int(train_data.breach_target.sum().item())
    negatives = len(train_data) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both SLA classes")

    actual_delay = tuning_data.delay_target.numpy()
    actual_breach = tuning_data.breach_target.numpy().astype(int)

    if len(np.unique(actual_breach)) != 2:
        raise ValueError("Tuning labels must contain both SLA classes")

    stormy = (
        tuning["Weatherconditions"]
        .astype("string")
        .str.contains("storm", case=False, regex=False, na=False)
        .to_numpy(dtype=bool)
    )
    festival = (
        tuning["Festival"]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(["yes", "true", "1"])
        .to_numpy(dtype=bool)
    )

    masks = {
        "overall": np.ones(len(tuning), dtype=bool),
        "stormy": stormy,
        "festival": festival,
        "stormy_and_festival": stormy & festival,
    }

    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = len(state.category_mappings["restaurant_key"]) + 1
    vocab_sizes["zone"] = len(state.category_mappings["zone_key"]) + 1

    selection_loader = DataLoader(selection_data, batch_size=256, shuffle=False)
    tuning_loader = DataLoader(tuning_data, batch_size=256, shuffle=False)

    results: list[dict[str, object]] = []

    for index, (name, delta) in enumerate(EXPERIMENTS, start=1):
        print(f"[{index}/5] Training {name}...", flush=True)

        # Reset the seed so each candidate starts from the same initialization.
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
            positive_weight=negatives / positives,
            max_epochs=3,
            patience=5,
        )
        trainer.delay_loss = (
            torch.nn.MSELoss()
            if delta is None
            else torch.nn.HuberLoss(delta=delta)
        )

        training_result = trainer.fit(train_loader, selection_loader)

        delay_parts: list[torch.Tensor] = []
        probability_parts: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in tuning_loader:
                delay, logit = model(
                    batch["dense"],
                    batch["categories"],
                    batch["text_embedding"],
                    batch["text_available"],
                )
                delay_parts.append(delay)
                probability_parts.append(torch.sigmoid(logit))

        predictions = torch.cat(delay_parts).numpy()
        probabilities = torch.cat(probability_parts).numpy()

        slices = {
            slice_name: regression_summary(actual_delay, predictions, mask)
            for slice_name, mask in masks.items()
        }
        average_precision = float(
            average_precision_score(actual_breach, probabilities)
        )

        results.append(
            {
                "model": name,
                "best_epoch_by_selection_loss": training_result.best_epoch,
                "tuning_average_precision_uncalibrated": average_precision,
                "slices": slices,
            }
        )

        print(
            f"  Tuning MAE: {format_value(slices['overall']['mae'])}; "
            f"RMSE: {format_value(slices['overall']['rmse'])}",
            flush=True,
        )

    print("Training same-split LightGBM regression baseline...", flush=True)

    x_train = prepare_features(train)
    x_tuning = prepare_features(tuning)
    categorical = ["restaurant_key", "zone_key"]
    numerical = [column for column in x_train.columns if column not in categorical]

    baseline = Pipeline(
        steps=[
            (
                "preprocessing",
                ColumnTransformer(
                    transformers=[
                        ("numbers", SimpleImputer(strategy="median"), numerical),
                        (
                            "categories",
                            OneHotEncoder(handle_unknown="ignore"),
                            categorical,
                        ),
                    ]
                ),
            ),
            (
                "regression",
                LGBMRegressor(
                    n_estimators=200,
                    random_state=42,
                    verbosity=-1,
                ),
            ),
        ]
    )

    baseline.fit(x_train, train["delay_min"].astype(float))
    baseline_predictions = baseline.predict(x_tuning)

    baseline_slices = {
        name: regression_summary(actual_delay, baseline_predictions, mask)
        for name, mask in masks.items()
    }
    results.append(
        {
            "model": "LightGBM baseline",
            "best_epoch_by_selection_loss": None,
            "tuning_average_precision_uncalibrated": None,
            "slices": baseline_slices,
        }
    )

    payload = {
        "status": "preliminary_validation_only",
        "source_sha256": source_hash,
        "seed": 42,
        "max_epochs_per_neural_model": 3,
        "training_rows": len(train),
        "model_selection_start": str(selection_dates[0]),
        "model_selection_end": str(selection_dates[-1]),
        "model_selection_rows": len(selection),
        "tuning_start": str(tuning_dates[0]),
        "tuning_end": str(tuning_dates[-1]),
        "tuning_rows": len(tuning),
        "tuning_period_previously_examined": True,
        "test_model_performance_evaluated": False,
        "labels_and_feature_provenance_provisional": True,
        "stormy_and_festival_definition": "intersection",
        "results": results,
    }

    lines = [
        "# Preliminary Huber and MSE Sweep",
        "",
        "## Scope",
        "",
        "This is a validation-only development experiment. Labels and",
        "feature provenance are provisional. The tuning dates were examined",
        "in earlier work, so these results are not an independent evaluation.",
        "No model performance was evaluated on the test split.",
        "",
        f"- Labelled training rows: {len(train)}.",
        f"- Model-selection dates: {selection_dates[0]} to {selection_dates[-1]}.",
        f"- Tuning dates: {tuning_dates[0]} to {tuning_dates[-1]}.",
        f"- Tuning rows: {len(tuning)}.",
        "- Each neural configuration trained for at most three epochs.",
        "- LightGBM was fitted on the same training rows and evaluated on",
        "  the same tuning rows using the same candidate feature columns.",
        "- The Stormy + Festival slice means the intersection of both flags.",
        "",
        "## Development results",
        "",
        "| Model | Overall MAE | Overall RMSE | Stormy + Festival MAE | Stormy + Festival RMSE |",
        "|---|---:|---:|---:|---:|",
    ]

    for item in results:
        slices = item["slices"]
        overall = slices["overall"]
        intersection = slices["stormy_and_festival"]
        lines.append(
            f"| {item['model']} | {format_value(overall['mae'])} | "
            f"{format_value(overall['rmse'])} | "
            f"{format_value(intersection['mae'])} | "
            f"{format_value(intersection['rmse'])} |"
        )

    lines.extend(
        [
            "",
            f"Stormy rows: {int(stormy.sum())}.",
            f"Festival rows: {int(festival.sum())}.",
            f"Stormy and festival rows: {int((stormy & festival).sum())}.",
            "N/A means the slice contained no rows.",
            "",
            "These probabilities are uncalibrated. No model was saved or",
            "promoted by this sweep. More tuning on these dates can overfit",
            "them; a later test evaluation must be reported honestly.",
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

    print("\nPRELIMINARY HUBER SWEEP COMPLETE")
    print("Report:", REPORT)
    print("Results:", RESULTS)
    print("No final test-set model evaluation was performed.")


if __name__ == "__main__":
    main()
