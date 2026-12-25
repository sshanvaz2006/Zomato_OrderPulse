"""Check preliminary training rows with OrderDataset and DataLoader."""

import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from orderpulse.data.splits import split_by_date
from orderpulse.features.encoding import CATEGORY_COLUMNS, CategoryEncoder
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.dataset import OrderDataset
from orderpulse.models.network import CATEGORY_ORDER


def main() -> None:
    """Prepare training-only preprocessing and inspect one batch."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, _, _, _ = split_by_date(orders)

    labelled = train["delay_min"].notna() & train["sla_breach"].notna()
    train = train.loc[labelled].copy()

    sample_count = 8
    if len(train) < sample_count:
        raise ValueError("Not enough labelled training rows for this check")

    features = select_candidate_features(train)
    numeric_columns = [
        column for column in features.columns if column not in CATEGORY_COLUMNS
    ]

    if len(numeric_columns) != 8:
        raise ValueError("Expected 8 preliminary numeric columns")

    # Fit all preprocessing on training rows only.
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(features[numeric_columns])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)

    encoder = CategoryEncoder().fit(features)
    encoded = encoder.transform(features)

    # Only the first eight slots contain current candidate features.
    dense = torch.zeros((sample_count, 32), dtype=torch.float32)
    dense[:, :8] = torch.tensor(
        scaled[:sample_count],
        dtype=torch.float32,
    )

    categories = {
        name: torch.zeros(sample_count, dtype=torch.long)
        for name in CATEGORY_ORDER
    }
    categories["restaurant"] = torch.tensor(
        encoded["restaurant_key_index"].iloc[:sample_count].to_numpy(),
        dtype=torch.long,
    )
    categories["zone"] = torch.tensor(
        encoded["zone_key_index"].iloc[:sample_count].to_numpy(),
        dtype=torch.long,
    )

    dataset = OrderDataset(
        dense=dense,
        categories=categories,
        text_embedding=torch.zeros((sample_count, 384), dtype=torch.float32),
        text_available=torch.zeros(sample_count, dtype=torch.bool),
        delay_target=torch.tensor(
            train["delay_min"].iloc[:sample_count].to_numpy(dtype="float32"),
            dtype=torch.float32,
        ),
        breach_target=torch.tensor(
            train["sla_breach"].iloc[:sample_count].to_numpy(dtype="float32"),
            dtype=torch.float32,
        ),
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    print("=== PRELIMINARY DATASET CHECK ===")
    print("Training rows used to fit preprocessing:", len(train))
    print("Orders in this small dataset:", len(dataset))
    print("Batch dense shape:", tuple(batch["dense"].shape))
    print("Batch text shape:", tuple(batch["text_embedding"].shape))
    print("Batch delay target shape:", tuple(batch["delay_target"].shape))
    print("Batch breach target shape:", tuple(batch["breach_target"].shape))
    print("Numeric placeholders: 24 of 32 slots")
    print("Text and five categories are unavailable placeholders.")
    print("No model trained; no files saved.")
    print("Feature availability and labels remain provisional.")


if __name__ == "__main__":
    main()
