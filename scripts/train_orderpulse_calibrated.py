"""Provisional chronological calibration and cost evaluation."""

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
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.temperature import apply_temperature, fit_temperature
from orderpulse.models.trainer import Trainer
from scripts.train_orderpulse_preliminary import labelled_rows, make_dataset


def main() -> None:
    """Train and evaluate using separate chronological validation periods."""
    torch.manual_seed(42)
    torch.set_num_threads(4)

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
    print("No model, preprocessing state, or calibration file saved.")


if __name__ == "__main__":
    main()
