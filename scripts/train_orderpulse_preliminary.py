"""Train OrderPulseNet briefly using provisional labels and features."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
)
from torch.utils.data import DataLoader

from orderpulse.data.splits import split_by_date
from orderpulse.evaluation.cost import CostAssumptions, choose_cost_threshold
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.dataset import OrderDataset
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.preprocessing_transform import transform_preliminary_inputs
from orderpulse.models.trainer import Trainer


def labelled_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with both provisional labels."""
    mask = rows["delay_min"].notna() & rows["sla_breach"].notna()
    return rows.loc[mask].copy()


def make_dataset(rows: pd.DataFrame, state: object) -> OrderDataset:
    """Transform candidate features and attach provisional targets."""
    from orderpulse.models.preprocessing_state import PreprocessingState

    if not isinstance(state, PreprocessingState):
        raise TypeError("Expected a PreprocessingState")

    features = select_candidate_features(rows)
    inputs = transform_preliminary_inputs(features, state)

    return OrderDataset(
        dense=inputs.dense,
        categories=inputs.categories,
        text_embedding=inputs.text_embedding,
        text_available=inputs.text_available,
        delay_target=torch.tensor(
            rows["delay_min"].to_numpy(dtype="float32"),
            dtype=torch.float32,
        ),
        breach_target=torch.tensor(
            rows["sla_breach"].to_numpy(dtype="float32"),
            dtype=torch.float32,
        ),
    )


def main() -> None:
    """Train briefly and report preliminary validation metrics."""
    torch.manual_seed(42)
    torch.set_num_threads(4)

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)

    train = labelled_rows(train)
    validation = labelled_rows(validation)

    if train.empty or validation.empty:
        raise ValueError("Training and validation rows must not be empty")

    # Fit preprocessing only on labelled training rows.
    state = fit_preprocessing_state(train)

    train_data = make_dataset(train, state)
    validation_data = make_dataset(validation, state)

    positives = int(train_data.breach_target.sum().item())
    negatives = len(train_data) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both SLA classes")

    positive_weight = negatives / positives
    batch_size = 256

    # BatchNorm cannot train on a final batch containing just one row.
    drop_last = len(train_data) % batch_size == 1

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(42),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
    )

    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = (
        len(state.category_mappings["restaurant_key"]) + 1
    )
    vocab_sizes["zone"] = len(state.category_mappings["zone_key"]) + 1

    model = OrderPulseNet(vocab_sizes)
    trainer = Trainer(
        model,
        positive_weight=positive_weight,
        max_epochs=3,
        patience=5,
    )

    print("=== PRELIMINARY ORDERPULSENET EXPERIMENT ===")
    print("Labelled training rows:", len(train_data))
    print("Labelled validation rows:", len(validation_data))
    print("Numeric features:", len(state.feature_names))
    print("Numeric placeholder slots:", 32 - len(state.feature_names))
    print(f"Training-only positive weight: {positive_weight:.2f}")
    print("Drop final training row:", drop_last)
    print("Training for up to three epochs...")

    result = trainer.fit(train_loader, validation_loader)

    for record in result.history:
        print(
            f"Epoch {record.epoch}: "
            f"train combined={record.training.combined:.4f}, "
            f"validation combined={record.validation.combined:.4f}"
        )

    model.eval()
    delay_batches: list[torch.Tensor] = []
    probability_batches: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in validation_loader:
            delay, breach_logit = model(
                batch["dense"],
                batch["categories"],
                batch["text_embedding"],
                batch["text_available"],
            )
            delay_batches.append(delay)
            probability_batches.append(torch.sigmoid(breach_logit))

    predicted_delay = torch.cat(delay_batches).numpy()
    probabilities = torch.cat(probability_batches).numpy()

    actual_delay = validation_data.delay_target.numpy()
    actual_breach = validation_data.breach_target.numpy().astype(int)

    if len(np.unique(actual_breach)) != 2:
        raise ValueError("Validation labels must contain both SLA classes")

    precision, recall, _ = precision_recall_curve(
        actual_breach,
        probabilities,
    )

    mae = mean_absolute_error(actual_delay, predicted_delay)
    rmse = np.sqrt(mean_squared_error(actual_delay, predicted_delay))
    average_precision = average_precision_score(actual_breach, probabilities)
    pr_auc = auc(recall, precision)
    f1 = f1_score(
        actual_breach,
        probabilities >= 0.5,
        zero_division=0,
    )

    print("\n=== PRELIMINARY VALIDATION RESULTS ===")
    print("Best epoch by validation combined loss:", result.best_epoch)
    print(f"MAE (minutes): {mae:.4f}")
    print(f"RMSE (minutes): {rmse:.4f}")
    print(f"Average precision: {average_precision:.4f}")
    print(f"Trapezoidal PR-AUC: {pr_auc:.4f}")
    print(f"F1 at uncalibrated threshold 0.5: {f1:.4f}")

    print("\n=== SIMULATED VALIDATION COST SWEEP ===")

    scenarios = [
        ("Reactive cost -30%", 95.0 * 0.7),
        ("PRD working assumption", 95.0),
        ("Reactive cost +30%", 95.0 * 1.3),
    ]

    for label, reactive_cost in scenarios:
        costs = CostAssumptions(reactive=reactive_cost)
        best = choose_cost_threshold(actual_breach, probabilities, costs)

        print(f"\n{label}:")
        print(f"  Selected threshold: {best.threshold:.2f}")
        print(f"  Baseline simulated cost: INR {best.baseline_cost:.2f}")
        print(f"  Selected simulated cost: INR {best.total_cost:.2f}")
        print(f"  Simulated savings per 1,000: INR {best.savings_per_1000:.2f}")

    print("\nThresholds were selected on validation data only.")
    print("Costs are assumptions; probabilities and labels are provisional.")


    print("\nLabels and feature availability remain provisional.")
    print("Probabilities are not calibrated; 0.5 is not a business threshold.")
    print("No test-set evaluation performed; no model or state saved.")


if __name__ == "__main__":
    main()
