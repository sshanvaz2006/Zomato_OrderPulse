"""Run a small provisional weighted PyTorch training experiment."""

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from orderpulse.data.splits import split_by_date
from orderpulse.features.encoding import CATEGORY_COLUMNS, CategoryEncoder
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.calibration import expected_calibration_error
from orderpulse.models.risk_model import RiskModel
from orderpulse.models.temperature import apply_temperature, fit_temperature


def labelled_rows(orders: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with both preliminary targets."""
    mask = orders["delay_min"].notna() & orders["sla_breach"].notna()
    return orders.loc[mask].copy()


def main() -> None:
    """Train briefly and report validation metrics."""
    torch.manual_seed(42)

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)

    train = labelled_rows(train)
    validation = labelled_rows(validation)

    train_features = select_candidate_features(train)
    validation_features = select_candidate_features(validation)

    numeric_columns = [
        column
        for column in train_features.columns
        if column not in CATEGORY_COLUMNS
    ]

    # Fit preprocessing on training rows only.
    imputer = SimpleImputer(strategy="median")
    train_imputed = imputer.fit_transform(train_features[numeric_columns])
    validation_imputed = imputer.transform(validation_features[numeric_columns])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_imputed)
    validation_scaled = scaler.transform(validation_imputed)

    # Learn category mappings from training data only.
    encoder = CategoryEncoder().fit(train_features)
    train_categories = encoder.transform(train_features)
    validation_categories = encoder.transform(validation_features)

    def make_tensors(
        scaled: np.ndarray,
        categories: pd.DataFrame,
        rows: pd.DataFrame,
    ) -> tuple[torch.Tensor, ...]:
        """Convert features and targets into tensors."""
        return (
            torch.tensor(scaled, dtype=torch.float32),
            torch.tensor(
                categories["restaurant_key_index"].to_numpy(),
                dtype=torch.long,
            ),
            torch.tensor(
                categories["zone_key_index"].to_numpy(),
                dtype=torch.long,
            ),
            torch.tensor(
                rows["delay_min"].to_numpy(dtype="float32"),
                dtype=torch.float32,
            ),
            torch.tensor(
                rows["sla_breach"].to_numpy(dtype="float32"),
                dtype=torch.float32,
            ),
        )

    train_tensors = make_tensors(train_scaled, train_categories, train)
    validation_tensors = make_tensors(
        validation_scaled,
        validation_categories,
        validation,
    )

    loader = DataLoader(
        TensorDataset(*train_tensors),
        batch_size=256,
        shuffle=True,
    )

    model = RiskModel(
        numeric_features=len(numeric_columns),
        restaurant_vocab_size=len(encoder.mappings["restaurant_key"]) + 1,
        zone_vocab_size=len(encoder.mappings["zone_key"]) + 1,
    )

    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    delay_loss_function = torch.nn.HuberLoss()

    # Calculate the class weight using training labels only.
    positive_count = int(train["sla_breach"].sum())
    negative_count = len(train) - positive_count

    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training data must contain both SLA classes.")

    positive_weight = negative_count / positive_count

    sla_loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32)
    )

    print("\n=== PROVISIONAL WEIGHTED PYTORCH EXPERIMENT ===")
    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Training positive-class weight: {positive_weight:.2f}")

    for epoch in range(1, 4):
        model.train()

        total_loss = 0.0
        total_delay_loss = 0.0
        total_sla_loss = 0.0

        for numeric, restaurant, zone, delay_target, sla_target in loader:
            optimiser.zero_grad()

            delay_prediction, sla_logit = model(
                numeric,
                restaurant,
                zone,
            )

            delay_loss = delay_loss_function(
                delay_prediction,
                delay_target,
            )
            sla_loss = sla_loss_function(
                sla_logit,
                sla_target,
            )
            loss = delay_loss + 5.0 * sla_loss

            loss.backward()
            optimiser.step()

            total_loss += loss.item() * len(numeric)
            total_delay_loss += delay_loss.item() * len(numeric)
            total_sla_loss += sla_loss.item() * len(numeric)

        print(
            f"Epoch {epoch}: combined={total_loss / len(train):.4f}, "
            f"delay={total_delay_loss / len(train):.4f}, "
            f"SLA={total_sla_loss / len(train):.4f}"
        )

    model.eval()

    (
        val_numeric,
        val_restaurant,
        val_zone,
        val_delay,
        val_sla,
    ) = validation_tensors

    with torch.no_grad():
        delay_prediction, sla_logit = model(
            val_numeric,
            val_restaurant,
            val_zone,
        )
        probabilities = torch.sigmoid(sla_logit)

    delay_errors = delay_prediction.numpy() - val_delay.numpy()
    probabilities_np = probabilities.numpy()
    labels_np = val_sla.numpy().astype(int)
    predicted_breaches = probabilities_np >= 0.5

    mae = np.mean(np.abs(delay_errors))
    rmse = np.sqrt(np.mean(delay_errors**2))
    average_precision = average_precision_score(
        labels_np,
        probabilities_np,
    )
    f1 = f1_score(
        labels_np,
        predicted_breaches,
        zero_division=0,
    )

    print("\n=== VALIDATION RESULTS ===")
    print(f"MAE (min): {mae:.2f}")
    print(f"RMSE (min): {rmse:.2f}")
    print(f"Average precision: {average_precision:.4f}")
    print(f"ECE (10 bins, uncalibrated): {expected_calibration_error(probabilities_np, labels_np):.4f}")
    print(f"F1 at 0.5 threshold: {f1:.4f}")
    print(f"Predicted breaches at 0.5: {predicted_breaches.sum():,}")
    precision = precision_score(labels_np, predicted_breaches, zero_division=0)
    recall = recall_score(labels_np, predicted_breaches, zero_division=0)

    print(f"Precision at 0.5: {precision:.4f}")
    print(f"Recall at 0.5: {recall:.4f}")
    print("\nProvisional labels; probabilities have not been calibrated.")
    print("Test data was not evaluated. No model or data was saved.")


    # Divide validation dates chronologically for fitting and checking.
    validation_dates = validation["order_placed_at"].dt.date.to_numpy()
    unique_dates = sorted(set(validation_dates))

    if len(unique_dates) < 2:
        raise ValueError("Need at least two validation dates.")

    midpoint = len(unique_dates) // 2
    fit_dates = unique_dates[:midpoint]
    check_dates = unique_dates[midpoint:]

    fit_mask = np.isin(validation_dates, fit_dates)
    check_mask = np.isin(validation_dates, check_dates)

    logits_np = sla_logit.detach().numpy()

    temperature = fit_temperature(
        logits_np[fit_mask],
        labels_np[fit_mask],
    )

    uncalibrated_check = probabilities_np[check_mask]
    calibrated_check = apply_temperature(
        logits_np[check_mask],
        temperature,
    )
    check_labels = labels_np[check_mask]

    ece_before = expected_calibration_error(
        uncalibrated_check,
        check_labels,
    )
    ece_after = expected_calibration_error(
        calibrated_check,
        check_labels,
    )

    print("\n=== CHRONOLOGICAL CALIBRATION CHECK ===")
    print(f"Temperature fitting dates: {fit_dates[0]} to {fit_dates[-1]}")
    print(f"Later check dates: {check_dates[0]} to {check_dates[-1]}")
    print(f"Temperature fitting rows: {fit_mask.sum():,}")
    print(f"Later check rows: {check_mask.sum():,}")
    print(f"Fitted temperature: {temperature:.4f}")
    print(f"Later-check ECE before scaling: {ece_before:.4f}")
    print(f"Later-check ECE after scaling: {ece_after:.4f}")

    def binary_nll(logits: np.ndarray, labels: np.ndarray) -> float:
        """Calculate binary negative log-likelihood from logits."""
        losses = np.logaddexp(0.0, logits) - labels * logits
        return float(np.mean(losses))

    fit_before = binary_nll(logits_np[fit_mask], labels_np[fit_mask])
    fit_after = binary_nll(
        logits_np[fit_mask] / temperature,
        labels_np[fit_mask],
    )
    check_before = binary_nll(logits_np[check_mask], check_labels)
    check_after = binary_nll(
        logits_np[check_mask] / temperature,
        check_labels,
    )

    print(f"Temperature-fitting NLL before scaling: {fit_before:.4f}")
    print(f"Temperature-fitting NLL after scaling: {fit_after:.4f}")
    print(f"Later-check NLL before scaling: {check_before:.4f}")
    print(f"Later-check NLL after scaling: {check_after:.4f}")
    print("Development results only; test data was not evaluated.")

if __name__ == "__main__":
    main()