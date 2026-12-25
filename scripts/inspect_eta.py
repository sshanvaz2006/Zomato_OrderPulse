"""Inspect synthetic promised ETAs for the OrderPulse dataset."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta


def main() -> None:
    """Calculate and summarise the synthetic promised ETA."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)

    orders_with_distance = add_distance_feature(valid_orders)
    orders_with_eta = add_promised_eta(orders_with_distance)

    eta = orders_with_eta["promised_eta_min"]

    print("\n=== SYNTHETIC PROMISED ETA INSPECTION ===")
    print(f"Orders inspected: {len(orders_with_eta):,}")
    print(f"Missing promised ETAs: {eta.isna().sum():,}")
    print(f"Minimum ETA: {eta.min()} minutes")
    print(f"Median ETA: {eta.median():.1f} minutes")
    print(f"Maximum ETA: {eta.max()} minutes")

    print("\nETAs are simulated using the PRD formula.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()
