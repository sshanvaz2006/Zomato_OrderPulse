"""Compare neural models with and without hypothetical source context."""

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
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.dataset import OrderDataset
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.preprocessing_state import PreprocessingState
from orderpulse.models.preprocessing_transform import (
    PreparedInputs,
    transform_preliminary_inputs,
)
from orderpulse.models.trainer import Trainer
from scripts.train_orderpulse_preliminary import labelled_rows

CONTEXT_COLUMNS = ("City", "Weatherconditions", "Road_traffic_density", "Festival")
CATEGORY_SOURCES = {
    "city": "City",
    "weather": "Weatherconditions",
    "traffic": "Road_traffic_density",
}


def normalized_context(rows: pd.DataFrame, column: str) -> pd.Series:
    """Normalize a source category in the same way as the baseline experiment."""
    return rows[column].astype("string").str.strip().fillna("__MISSING__").astype(str)


def fit_context_mappings(training_rows: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Fit category vocabularies on supplied training rows only."""
    if training_rows.empty or not training_rows.columns.is_unique:
        raise ValueError("Training rows must be non-empty with unique columns")

    missing = [column for column in CONTEXT_COLUMNS if column not in training_rows]
    if missing:
        raise ValueError(f"Missing context columns: {missing}")

    mappings: dict[str, dict[str, int]] = {}
    for column in CONTEXT_COLUMNS:
        values = sorted(normalized_context(training_rows, column).unique().tolist())
        mappings[column] = {value: index for index, value in enumerate(values, 1)}

    return mappings


def add_hypothetical_context(
    rows: pd.DataFrame,
    inputs: PreparedInputs,
    mappings: dict[str, dict[str, int]],
    numeric_width: int,
) -> PreparedInputs:
    """Add experimental context without mutating the preliminary inputs."""
    if set(mappings) != set(CONTEXT_COLUMNS):
        raise ValueError("All context mappings are required")
    if len(rows) != inputs.dense.shape[0]:
        raise ValueError("Rows and prepared inputs must align")
    if numeric_width < 0:
        raise ValueError("Numeric width must not be negative")

    festival_mapping = mappings["Festival"]
    if numeric_width + len(festival_mapping) > inputs.dense.shape[1]:
        raise ValueError("Not enough dense slots for festival categories")

    dense = inputs.dense.clone()
    categories = dict(inputs.categories)

    for destination, source in CATEGORY_SOURCES.items():
        values = normalized_context(rows, source)
        indices = (
            values.map(mappings[source])
            .fillna(0)
            .to_numpy(dtype=np.int64)
        )
        categories[destination] = torch.from_numpy(indices)

    festival = normalized_context(rows, "Festival")
    for value, index in festival_mapping.items():
        dense[:, numeric_width + index - 1] = torch.from_numpy(
            festival.eq(value).to_numpy(dtype=np.float32)
        )

    return PreparedInputs(
        dense=dense,
        categories=categories,
        text_embedding=inputs.text_embedding,
        text_available=inputs.text_available,
    )


def make_dataset(
    rows: pd.DataFrame,
    state: PreprocessingState,
    mappings: dict[str, dict[str, int]] | None,
) -> OrderDataset:
    """Prepare provisional model inputs and labels."""
    features = select_candidate_features(rows)
    inputs = transform_preliminary_inputs(features, state)

    if mappings is not None:
        inputs = add_hypothetical_context(
            rows,
            inputs,
            mappings,
            numeric_width=len(state.feature_names),
        )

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


def predict(
    model: OrderPulseNet,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    """Return delay predictions and uncalibrated breach probabilities."""
    model.eval()
    delay_parts: list[torch.Tensor] = []
    probability_parts: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in loader:
            delay, logit = model(
                batch["dense"],
                batch["categories"],
                batch["text_embedding"],
                batch["text_available"],
            )
            delay_parts.append(delay)
            probability_parts.append(torch.sigmoid(logit))

    return torch.cat(delay_parts).numpy(), torch.cat(probability_parts).numpy()


def main() -> None:
    """Train two fixed configurations on training-only preprocessing."""
    torch.set_num_threads(4)

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)
    train = labelled_rows(train)
    validation = labelled_rows(validation)

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())
    if train.empty or len(unique_dates) < 7:
        raise ValueError("Training rows and seven validation dates are required")

    selection_dates = unique_dates[:2]
    later_dates = unique_dates[-2:]
    selection = validation.loc[dates.isin(selection_dates)].copy()
    later = validation.loc[dates.isin(later_dates)].copy()

    if selection.empty or later.empty or later["sla_breach"].nunique() != 2:
        raise ValueError("Selection and later periods need usable labelled rows")

    # Both base preprocessing and experimental vocabularies see training only.
    state = fit_preprocessing_state(train)
    context_mappings = fit_context_mappings(train)

    positives = int(train["sla_breach"].astype(int).sum())
    negatives = len(train) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both classes")

    print("=== PRELIMINARY NEURAL CONTEXT COMPARISON ===")
    print(f"Training rows: {len(train):,}")
    print(f"Model-selection dates: {selection_dates[0]} to {selection_dates[-1]}")
    print(f"Later development dates: {later_dates[0]} to {later_dates[-1]}")
    print(f"Later development rows: {len(later):,}")
    print("Context availability at placement is unverified.")
    print("Validation dates were previously examined; results are not independent.")

    for include_context in (False, True):
        label = "Existing inputs" if not include_context else "Inputs plus context"
        print(f"\nTraining {label}...", flush=True)

        active_mappings = context_mappings if include_context else None
        train_data = make_dataset(train, state, active_mappings)
        selection_data = make_dataset(selection, state, active_mappings)
        later_data = make_dataset(later, state, active_mappings)

        vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
        vocab_sizes["restaurant"] = len(state.category_mappings["restaurant_key"]) + 1
        vocab_sizes["zone"] = len(state.category_mappings["zone_key"]) + 1

        if include_context:
            for destination, source in CATEGORY_SOURCES.items():
                vocab_sizes[destination] = len(context_mappings[source]) + 1

        torch.manual_seed(42)
        model = OrderPulseNet(vocab_sizes)
        trainer = Trainer(
            model,
            positive_weight=0.5 * negatives / positives,
            classification_weight=5.0,
            max_epochs=3,
            patience=5,
        )
        trainer.delay_loss = torch.nn.HuberLoss(delta=12.0)

        train_loader = DataLoader(
            train_data,
            batch_size=256,
            shuffle=True,
            drop_last=len(train_data) % 256 == 1,
            generator=torch.Generator().manual_seed(42),
        )
        selection_loader = DataLoader(selection_data, batch_size=256, shuffle=False)
        later_loader = DataLoader(later_data, batch_size=256, shuffle=False)

        training_result = trainer.fit(train_loader, selection_loader)
        predicted_delay, probability = predict(model, later_loader)

        actual_delay = later["delay_min"].astype(float).to_numpy()
        actual_breach = later["sla_breach"].astype(int).to_numpy()
        precision, recall, _ = precision_recall_curve(actual_breach, probability)

        print(f"  Best epoch by selection loss: {training_result.best_epoch}")
        print(f"  MAE: {mean_absolute_error(actual_delay, predicted_delay):.4f}")
        print(
            f"  RMSE: "
            f"{np.sqrt(mean_squared_error(actual_delay, predicted_delay)):.4f}"
        )
        print(f"  Average precision: {average_precision_score(actual_breach, probability):.4f}")
        print(f"  Trapezoidal PR-AUC: {auc(recall, precision):.4f}")
        print(
            "  F1 at uncalibrated 0.5: "
            f"{f1_score(actual_breach, probability >= 0.5, zero_division=0):.4f}"
        )

    print("\nNo test model performance was evaluated.")
    print("No model or data was saved. Context fields are not approved features.")


if __name__ == "__main__":
    main()
