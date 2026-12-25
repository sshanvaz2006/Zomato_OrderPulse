"""Inspect time-based features for OrderPulse orders."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.timestamps import add_timestamps
from orderpulse.features.temporal import add_temporal_features


def main() -> None:
    """Create and summarise temporal features in memory."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)
    timestamped_orders = add_timestamps(valid_orders)
    featured_orders = add_temporal_features(timestamped_orders)

    hours = featured_orders["order_hour"]

    print("\n=== TEMPORAL FEATURE INSPECTION ===")
    print(f"Orders inspected: {len(featured_orders):,}")
    print(f"Missing order hours: {hours.isna().sum():,}")
    print(f"Earliest hour value: {hours.min()}")
    print(f"Latest hour value: {hours.max()}")
    print(f"Missing hour_sin: {featured_orders['hour_sin'].isna().sum():,}")
    print(f"Missing hour_cos: {featured_orders['hour_cos'].isna().sum():,}")

    print("\nInspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()