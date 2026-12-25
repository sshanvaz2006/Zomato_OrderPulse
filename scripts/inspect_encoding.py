"""Inspect training-only category encodings."""

from pathlib import Path

import pandas as pd

from orderpulse.data.splits import split_by_date
from orderpulse.features.encoding import CategoryEncoder
from orderpulse.features.model_inputs import select_candidate_features


def labelled_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Select candidate features from orders with an SLA label."""
    labelled = orders.loc[orders["sla_breach"].notna()].copy()
    return select_candidate_features(labelled)


def show_unknown_counts(
    name: str,
    features: pd.DataFrame,
    encoder: CategoryEncoder,
) -> None:
    """Print the number of rows mapped to the unknown index."""
    encoded = encoder.transform(features)

    print(f"\n{name}")
    print(f"  Rows: {len(encoded):,}")
    print(
        "  Unknown restaurant indexes:",
        f"{encoded['restaurant_key_index'].eq(0).sum():,}",
    )
    print(
        "  Unknown zone indexes:",
        f"{encoded['zone_key_index'].eq(0).sum():,}",
    )


def main() -> None:
    """Fit on training data and inspect the other time splits."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)
    train, validation, test, _ = split_by_date(orders)

    train_features = labelled_features(train)
    validation_features = labelled_features(validation)
    test_features = labelled_features(test)

    # Only training categories are used to create the mappings.
    encoder = CategoryEncoder().fit(train_features)

    print("\n=== CATEGORY ENCODING INSPECTION ===")
    print(f"Training restaurants learned: {len(encoder.mappings['restaurant_key']):,}")
    print(f"Training zones learned: {len(encoder.mappings['zone_key']):,}")

    show_unknown_counts("Training", train_features, encoder)
    show_unknown_counts("Validation", validation_features, encoder)
    show_unknown_counts("Test", test_features, encoder)

    print("\nIndex 0 means missing or not seen in training.")
    print("Inspection only: no model was trained and no file was saved.")


if __name__ == "__main__":
    main()