"""Train and save a provisional chronological calibration experiment."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
)
from torch.utils.data import DataLoader

from orderpulse.data.splits import split_by_date
from orderpulse.evaluation.cost import (
    CostAssumptions,
    choose_cost_threshold,
    evaluate_threshold,
)
from orderpulse.models.calibration import expected_calibration_error
from orderpulse.models.checkpoint import load_model_weights, save_model_weights
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.preprocessing_state import (
    load_preprocessing_state,
    save_preprocessing_state,
)
from orderpulse.models.temperature import apply_temperature, fit_temperature
from orderpulse.models.trainer import Trainer
from scripts.train_orderpulse_preliminary import labelled_rows, make_dataset


def write_json(path: Path, content: dict[str, object]) -> None:
    """Write JSON exclusively and reject non-finite values."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> None:
    """Train and evaluate using separate chronological validation periods."""
    torch.manual_seed(42)
    torch.set_num_threads(4)

    source = Path("data/processed/orders_interim.parquet")
    output = Path("artifacts/models/preliminary_chronological_v1")

    if not source.is_file():
        raise FileNotFoundError("Interim orders file was not found")

    if output.exists():
        raise FileExistsError("Output directory exists; refusing to overwrite")

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)

    train = labelled_rows(train)
    validation = labelled_rows(validation)

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())

    if len(unique_dates) < 7:
        raise ValueError(
            "This experiment needs at least seven labelled validation dates"
        )

    # For seven dates: 2 for checkpoint selection, 2 for calibration,
    # 1 for threshold selection, and the final 2 for the later check.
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

    print("=== CHRONOLOGICAL VALIDATION GROUPS ===")

    for name, rows in groups.items():
        labels = rows["sla_breach"]
        positives = int(labels.sum())
        negatives = len(rows) - positives

        print(
            f"{name}: {date_groups[name][0]} to {date_groups[name][-1]} | "
            f"rows={len(rows)} | breaches={positives}"
        )

        if len(rows) == 0 or positives == 0 or negatives == 0:
            raise ValueError(
                f"{name} needs both SLA classes for this experiment"
            )

    # Preprocessing and class weight use training rows only.
    state = fit_preprocessing_state(train)

    train_data = make_dataset(train, state)
    group_data = {
        name: make_dataset(rows, state)
        for name, rows in groups.items()
    }

    positives = int(train_data.breach_target.sum().item())
    negatives = len(train_data) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("Training data needs both SLA classes")

    batch_size = 256
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_data) % batch_size == 1,
        generator=torch.Generator().manual_seed(42),
    )

    loaders = {
        name: DataLoader(data, batch_size=batch_size, shuffle=False)
        for name, data in group_data.items()
    }

    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = (
        len(state.category_mappings["restaurant_key"]) + 1
    )
    vocab_sizes["zone"] = len(state.category_mappings["zone_key"]) + 1

    model = OrderPulseNet(vocab_sizes)
    trainer = Trainer(
        model,
        positive_weight=negatives / positives,
        max_epochs=3,
        patience=5,
    )

    print("\nTraining for up to three epochs...")
    result = trainer.fit(train_loader, loaders["model_selection"])

    for record in result.history:
        print(
            f"Epoch {record.epoch}: "
            f"train={record.training.combined:.4f}, "
            f"model-selection={record.validation.combined:.4f}"
        )

    print("Best epoch:", result.best_epoch)

    def predict(name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return delay predictions and raw logits for one group."""
        delay_parts = []
        logit_parts = []

        model.eval()

        with torch.no_grad():
            for batch in loaders[name]:
                delay, logit = model(
                    batch["dense"],
                    batch["categories"],
                    batch["text_embedding"],
                    batch["text_available"],
                )
                delay_parts.append(delay)
                logit_parts.append(logit)

        return torch.cat(delay_parts).numpy(), torch.cat(logit_parts).numpy()

    _, calibration_logits = predict("calibration")
    calibration_labels = group_data["calibration"].breach_target.numpy()

    temperature = fit_temperature(calibration_logits, calibration_labels)

    _, threshold_logits = predict("threshold_selection")
    threshold_labels = group_data["threshold_selection"].breach_target.numpy()
    threshold_probabilities = apply_temperature(threshold_logits, temperature)

    later_delay, later_logits = predict("later_check")
    later_data = group_data["later_check"]
    later_labels = later_data.breach_target.numpy()
    later_actual_delay = later_data.delay_target.numpy()

    uncalibrated = apply_temperature(later_logits, 1.0)
    calibrated = apply_temperature(later_logits, temperature)

    precision, recall, _ = precision_recall_curve(later_labels, calibrated)

    print("\n=== LATER VALIDATION CHECK ===")
    print(f"Fitted temperature: {temperature:.4f}")
    print(
        f"MAE (minutes): "
        f"{mean_absolute_error(later_actual_delay, later_delay):.4f}"
    )
    print(
        f"RMSE (minutes): "
        f"{np.sqrt(mean_squared_error(later_actual_delay, later_delay)):.4f}"
    )
    print(
        f"Average precision: "
        f"{average_precision_score(later_labels, calibrated):.4f}"
    )
    print(f"Trapezoidal PR-AUC: {auc(recall, precision):.4f}")
    print(f"NLL before: {log_loss(later_labels, uncalibrated):.4f}")
    print(f"NLL after:  {log_loss(later_labels, calibrated):.4f}")
    print(
        f"ECE before: "
        f"{expected_calibration_error(uncalibrated, later_labels):.4f}"
    )
    print(
        f"ECE after:  "
        f"{expected_calibration_error(calibrated, later_labels):.4f}"
    )

    print("\n=== SIMULATED COST SENSITIVITY ===")

    for description, reactive_cost in (
        ("Reactive cost -30%", 95.0 * 0.7),
        ("PRD working assumption", 95.0),
        ("Reactive cost +30%", 95.0 * 1.3),
    ):
        costs = CostAssumptions(reactive=reactive_cost)

        # Select on one period, then evaluate that fixed threshold later.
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

        savings_percent = (
            100 * (checked.baseline_cost - checked.total_cost)
            / checked.baseline_cost
        )

        print(f"\n{description}:")
        print(f"  Threshold selected earlier: {selected.threshold:.2f}")
        print(f"  Later simulated baseline cost: INR {checked.baseline_cost:.2f}")
        print(f"  Later simulated selected cost: INR {checked.total_cost:.2f}")
        print(f"  Later simulated savings: {savings_percent:.2f}%")
        print(
            f"  Later simulated savings per 1,000: "
            f"INR {checked.savings_per_1000:.2f}"
        )

        if description == "PRD working assumption":
            predicted = calibrated >= selected.threshold
            print(
                f"  Later F1 at selected threshold: "
                f"{f1_score(later_labels, predicted, zero_division=0):.4f}"
            )

    print("\nLabels and feature availability remain provisional.")
    print("Earlier experiments examined the overall validation period.")
    print("Costs are assumptions; no credits or actions were executed.")
    print("No final test-set evaluation performed.")
    # Record all three simulated cost scenarios without executing actions.
    cost_results = {}

    for name, reactive_cost in (
        ("reactive_minus_30_percent", 95.0 * 0.7),
        ("standard", 95.0),
        ("reactive_plus_30_percent", 95.0 * 1.3),
    ):
        assumptions = CostAssumptions(reactive=reactive_cost)
        selected_cost = choose_cost_threshold(
            threshold_labels,
            threshold_probabilities,
            assumptions,
        )
        later_cost = evaluate_threshold(
            later_labels,
            calibrated,
            selected_cost.threshold,
            assumptions,
        )
        cost_results[name] = {
            "assumptions": asdict(assumptions),
            "selected_on_threshold_period": asdict(selected_cost),
            "checked_on_later_period": asdict(later_cost),
        }

    standard_threshold = cost_results["standard"][
        "selected_on_threshold_period"
    ]["threshold"]

    periods = {
        name: {
            "start_date": str(group_dates[0]),
            "end_date": str(group_dates[-1]),
            "rows": len(groups[name]),
            "breaches": int(groups[name]["sla_breach"].sum()),
        }
        for name, group_dates in date_groups.items()
    }

    ece_before = float(expected_calibration_error(uncalibrated, later_labels))
    ece_after = float(expected_calibration_error(calibrated, later_labels))

    config = {
        "status": "preliminary_not_promoted",
        "model_class": "OrderPulseNet",
        "vocab_sizes": vocab_sizes,
        "seed": 42,
        "batch_size": batch_size,
        "max_epochs": 3,
        "source_file": str(source),
        "source_sha256": source_hash,
        "training_rows": len(train_data),
        "validation_periods": periods,
        "feature_names": list(state.feature_names),
        "dense_width": state.dense_width,
        "text_width": state.text_width,
        "text_embedding_status": "placeholder_not_real_text",
        "label_status": "synthetic_eta_and_unconfirmed_duration_origin",
        "feature_availability_verified": False,
        "later_validation_previously_examined": True,
        "test_evaluated": False,
        "torch_version": str(torch.__version__),
    }

    calibration = {
        "status": "temperature_fitted_preliminary",
        "method": "scalar_temperature_on_breach_logits",
        "temperature": float(temperature),
        "periods": periods,
        "standard_simulated_threshold": float(standard_threshold),
        "threshold_is_not_action_authorization": True,
        "later_validation_previously_examined": True,
        "test_evaluated": False,
    }

    metrics = {
        "status": "development_validation_only",
        "best_epoch": result.best_epoch,
        "best_model_selection_loss": result.best_validation_loss,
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
        "later_nll_before": float(log_loss(later_labels, uncalibrated)),
        "later_nll_after": float(log_loss(later_labels, calibrated)),
        "later_ece_before": ece_before,
        "later_ece_after": ece_after,
        "later_f1_at_standard_threshold": float(
            f1_score(
                later_labels,
                calibrated >= standard_threshold,
                zero_division=0,
            )
        ),
        "simulated_cost_scenarios": cost_results,
        "training_history": [asdict(record) for record in result.history],
        "later_validation_previously_examined": True,
        "test_evaluated": False,
    }

    # Leave an incomplete marker if saving or verification fails.
    output.mkdir(parents=True, exist_ok=False)
    marker = output / "INCOMPLETE.txt"
    marker.write_text(
        "Do not use: artifact creation or verification is incomplete.\\n",
        encoding="utf-8",
    )

    weights_path = output / "model.pt"
    preprocessing_path = output / "preprocessing.json"
    calibration_path = output / "calibration.json"

    save_model_weights(model, weights_path)
    save_preprocessing_state(state, preprocessing_path)
    write_json(output / "config.json", config)
    write_json(output / "metrics.json", metrics)
    write_json(calibration_path, calibration)

    restored_state = load_preprocessing_state(preprocessing_path)

    if restored_state != state:
        raise ValueError("Preprocessing state did not round-trip")

    restored_model = OrderPulseNet(vocab_sizes)
    load_model_weights(restored_model, weights_path)

    sample = next(iter(loaders["calibration"]))

    with torch.no_grad():
        original_outputs = model(
            sample["dense"],
            sample["categories"],
            sample["text_embedding"],
            sample["text_available"],
        )
        restored_outputs = restored_model(
            sample["dense"],
            sample["categories"],
            sample["text_embedding"],
            sample["text_available"],
        )

    for original, restored in zip(original_outputs, restored_outputs, strict=True):
        torch.testing.assert_close(original, restored)

    saved_calibration = json.loads(calibration_path.read_text(encoding="utf-8"))

    if saved_calibration["temperature"] != temperature:
        raise ValueError("Temperature did not round-trip")

    marker.unlink()

    print("\\nPRELIMINARY CHRONOLOGICAL ARTIFACT SAVED AND CHECKED")
    print("Directory:", output)
    print(f"Temperature: {temperature:.4f}")
    print(f"Standard simulated threshold: {standard_threshold:.2f}")
    print(f"Later ECE before/after: {ece_before:.4f} / {ece_after:.4f}")
    print("Not promoted, not connected to API, and not action authorization.")
    print("The final test split was not evaluated.")


if __name__ == "__main__":
    main()
