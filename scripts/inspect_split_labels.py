"""Inspect simulated labels across time-based data splits."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.labels import add_labels
from orderpulse.data.splits import split_by_date
from orderpulse.data.timestamps import add_timestamps
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta


def show_label_counts(name: str, orders: pd.DataFrame) -> None:
    """Print label counts for one group of orders."""
    labels = orders["sla_breach"]

    breaches = int(labels.eq(1).sum())
    no_breach = int(labels.eq(0).sum())
    missing = int(labels.isna().sum())

    print(f"\n{name}")
    print(f"  Total rows: {len(orders):,}")
    print(f"  Breaches: {breaches:,}")
    print(f"  No breach: {no_breach:,}")
    print(f"  Missing label: {missing:,}")


def main() -> None:
    """Build the current data in memory and inspect each split."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw = pd.read_csv(data_path)
    basic = clean_orders(raw)
    coordinates, _ = clean_coordinates(basic)
    timestamped = add_timestamps(coordinates)
    with_distance = add_distance_feature(timestamped)
    with_eta = add_promised_eta(with_distance)
    labelled = add_labels(with_eta)

    train, validation, test, missing_time = split_by_date(labelled)

    print("\n=== LABELS BY TIME SPLIT ===")
    show_label_counts("Training", train)
    show_label_counts("Validation", validation)
    show_label_counts("Test", test)
    show_label_counts("Missing order timestamp", missing_time)

    eligible = (
        labelled["order_placed_at"].notna()
        & labelled["sla_breach"].notna()
    )

    print(f"\nRows with timestamp and label: {eligible.sum():,}")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()