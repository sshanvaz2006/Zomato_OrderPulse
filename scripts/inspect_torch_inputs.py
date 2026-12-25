"""Inspect training-only preprocessing for preliminary PyTorch inputs."""

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from orderpulse.data.splits import split_by_date
from orderpulse.features.encoding import CATEGORY_COLUMNS, CategoryEncoder
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.risk_model import RiskModel


def labelled_rows(orders: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with both targets for this preliminary inspection."""
    mask = orders["delay_min"].notna() & orders["sla_breach"].notna()
    return orders.loc[mask].copy()


def main() -> None:
    """Prepare and inspect tensors without saving or training."""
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

    # Fit the imputer and scaler on training data only.
    imputer = SimpleImputer(strategy="median")
    train_imputed = imputer.fit_transform(train_features[numeric_columns])
    validation_imputed = imputer.transform(validation_features[numeric_columns])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_imputed)
    validation_scaled = scaler.transform(validation_imputed)

    # Learn restaurant and zone mappings from training data only.
    encoder = CategoryEncoder().fit(train_features)
    train_categories = encoder.transform(train_features)
    validation_categories = encoder.transform(validation_features)

    train_numeric = torch.tensor(train_scaled, dtype=torch.float32)
    validation_numeric = torch.tensor(validation_scaled, dtype=torch.float32)

    train_restaurant = torch.tensor(
        train_categories["restaurant_key_index"].to_numpy(),
        dtype=torch.long,
    )
    validation_restaurant = torch.tensor(
        validation_categories["restaurant_key_index"].to_numpy(),
        dtype=torch.long,
    )

    train_zone = torch.tensor(
        train_categories["zone_key_index"].to_numpy(),
        dtype=torch.long,
    )
    validation_zone = torch.tensor(
        validation_categories["zone_key_index"].to_numpy(),
        dtype=torch.long,
    )

    print("\n=== PRELIMINARY PYTORCH INPUTS ===")
    print("Numeric columns:", numeric_columns)
    print("Training numeric shape:", tuple(train_numeric.shape))
    print("Validation numeric shape:", tuple(validation_numeric.shape))
    print("Training restaurant shape:", tuple(train_restaurant.shape))
    print("Validation restaurant shape:", tuple(validation_restaurant.shape))
    print("Training zone shape:", tuple(train_zone.shape))
    print("Validation zone shape:", tuple(validation_zone.shape))

    print(
        "Restaurant vocabulary size including unknown:",
        len(encoder.mappings["restaurant_key"]) + 1,
    )
    print(
        "Zone vocabulary size including unknown:",
        len(encoder.mappings["zone_key"]) + 1,
    )
    print("Unknown validation restaurants:", int((validation_restaurant == 0).sum()))
    print("Unknown validation zones:", int((validation_zone == 0).sum()))
    print(
        "Numeric tensors are finite:",
        bool(np.isfinite(train_scaled).all() and np.isfinite(validation_scaled).all()),
    )

    print("\nTraining data only was used to fit preprocessing.")
    print("No model was trained; no files were changed or saved.")
    print("Labels remain provisional.")
        # Check that a small batch can pass through the untrained model.
    torch.manual_seed(42)

    model = RiskModel(
        numeric_features=len(numeric_columns),
        restaurant_vocab_size=len(encoder.mappings["restaurant_key"]) + 1,
        zone_vocab_size=len(encoder.mappings["zone_key"]) + 1,
    )
    model.eval()

    with torch.no_grad():
        delay, sla_logit = model(
            train_numeric[:4],
            train_restaurant[:4],
            train_zone[:4],
        )

    print("\n=== UNTRAINED MODEL SMOKE TEST ===")
    print("Delay output shape:", tuple(delay.shape))
    print("SLA logit output shape:", tuple(sla_logit.shape))
    print(
        "Outputs are finite:",
        bool(torch.isfinite(delay).all() and torch.isfinite(sla_logit).all()),
    )
        # Check both losses and gradient calculation on four training rows.
    delay_target = torch.tensor(
        train["delay_min"].iloc[:4].to_numpy(dtype="float32"),
        dtype=torch.float32,
    )
    sla_target = torch.tensor(
        train["sla_breach"].iloc[:4].to_numpy(dtype="float32"),
        dtype=torch.float32,
    )

    model.train()
    model.zero_grad()

    delay_prediction, sla_prediction = model(
        train_numeric[:4],
        train_restaurant[:4],
        train_zone[:4],
    )

    delay_loss = torch.nn.HuberLoss()(delay_prediction, delay_target)
    sla_loss = torch.nn.BCEWithLogitsLoss()(sla_prediction, sla_target)
    combined_loss = delay_loss + sla_loss

    combined_loss.backward()

    gradients_finite = all(
        parameter.grad is not None
        and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )

    print("\n=== LOSS AND GRADIENT CHECK ===")
    print("Delay loss is finite:", bool(torch.isfinite(delay_loss)))
    print("SLA loss is finite:", bool(torch.isfinite(sla_loss)))
    print("Model gradients are finite:", gradients_finite)
    print("No optimiser step was performed; model weights were not updated.")
        # Make one in-memory update using the gradients calculated above.
    before = model.delay_head.weight.detach().clone()

    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    optimiser.step()

    weights_changed = not torch.equal(before, model.delay_head.weight.detach())

    print("\n=== ONE-STEP OPTIMISER CHECK ===")
    print("Delay-head weights changed:", weights_changed)
    print("One update used four training rows; no model was saved.")


if __name__ == "__main__":
    main()