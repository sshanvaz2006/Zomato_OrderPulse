"""Inspect preliminary model inputs across time-based splits."""

from pathlib import Path

import pandas as pd

from orderpulse.data.splits import split_by_date
from orderpulse.features.model_inputs import select_candidate_features


def show_split(name: str, orders: pd.DataFrame) -> None:
    """Count labelled rows and inspect their candidate inputs."""
    labelled = orders.loc[orders["sla_breach"].notna()].copy()
    features = select_candidate_features(labelled)

    print(f"\n{name}")
    print(f"  Labelled orders: {len(labelled):,}")
    print(f"  Candidate input columns: {len(features.columns)}")


def main() -> None:
    """Inspect inputs without training a model or saving another file."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)

    # Split by date first; do not fit any preprocessing here.
    train, validation, test, missing_time = split_by_date(orders)

    print("\n=== CANDIDATE MODEL INPUT INSPECTION ===")
    show_split("Training", train)
    show_split("Validation", validation)
    show_split("Test", test)

    features = select_candidate_features(train)

    print(f"\nOrders missing placement timestamps: {len(missing_time):,}")
    print("\nCandidate columns:")
    for column in features.columns:
        print(f"  - {column}")

    print("\nInspection only: no model was trained and no file was saved.")


if __name__ == "__main__":
    main()