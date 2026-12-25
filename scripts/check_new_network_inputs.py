"""Check preliminary data shapes against the untrained OrderPulseNet."""

import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from orderpulse.data.splits import split_by_date
from orderpulse.features.encoding import CATEGORY_COLUMNS, CategoryEncoder
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet


def main() -> None:
    """Run an in-memory forward pass using preliminary training rows."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, _, _, _ = split_by_date(orders)

    features = select_candidate_features(train)

    numeric_columns = [
        column for column in features.columns if column not in CATEGORY_COLUMNS
    ]

    if len(numeric_columns) != 8:
        raise ValueError(
            f"Expected 8 preliminary numeric features; found {len(numeric_columns)}"
        )

    # Fit preprocessing on training rows only.
    imputer = SimpleImputer(strategy="median")
    numeric_imputed = imputer.fit_transform(features[numeric_columns])

    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(numeric_imputed)

    encoder = CategoryEncoder().fit(features)
    encoded = encoder.transform(features)

    batch_size = 4

    # The 24 remaining slots are placeholders, not additional features.
    dense = torch.zeros((batch_size, 32), dtype=torch.float32)
    dense[:, :8] = torch.tensor(
        numeric_scaled[:batch_size],
        dtype=torch.float32,
    )

    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = len(encoder.mappings["restaurant_key"]) + 1
    vocab_sizes["zone"] = len(encoder.mappings["zone_key"]) + 1

    categories = {
        name: torch.zeros(batch_size, dtype=torch.long)
        for name in CATEGORY_ORDER
    }
    categories["restaurant"] = torch.tensor(
        encoded["restaurant_key_index"].iloc[:batch_size].to_numpy(),
        dtype=torch.long,
    )
    categories["zone"] = torch.tensor(
        encoded["zone_key_index"].iloc[:batch_size].to_numpy(),
        dtype=torch.long,
    )

    # No kitchen notes are used in this check.
    text = torch.zeros((batch_size, 384), dtype=torch.float32)
    text_available = torch.zeros(batch_size, dtype=torch.bool)

    model = OrderPulseNet(vocab_sizes)
    model.eval()

    with torch.no_grad():
        delay, breach_logit = model(
            dense,
            categories,
            text,
            text_available,
        )

    print("=== PRELIMINARY NETWORK INPUT CHECK ===")
    print("Numeric feature names:", numeric_columns)
    print("Dense shape:", tuple(dense.shape))
    print("Real numeric columns used:", len(numeric_columns))
    print("Placeholder numeric slots:", 32 - len(numeric_columns))
    print("Restaurant and zone categories: encoded from training rows")
    print("Other five categories: unknown placeholders")
    print("Text available:", bool(text_available.any()))
    print("Delay output shape:", tuple(delay.shape))
    print("Breach-logit output shape:", tuple(breach_logit.shape))
    print(
        "Outputs finite:",
        bool(torch.isfinite(delay).all() and torch.isfinite(breach_logit).all()),
    )
    print("Untrained model; no weights or preprocessing were saved.")
    print("Feature availability and labels remain provisional.")


if __name__ == "__main__":
    main()
