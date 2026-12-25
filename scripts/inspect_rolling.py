"""Inspect the 30-minute restaurant order-count feature."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.restaurant_keys import add_restaurant_key
from orderpulse.data.timestamps import add_timestamps
from orderpulse.features.rolling import add_kitchen_load


def main() -> None:
    """Calculate and summarise rolling counts without saving a file."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)
    timestamped_orders = add_timestamps(valid_orders)
    keyed_orders = add_restaurant_key(timestamped_orders)
    featured_orders = add_kitchen_load(keyed_orders)

    load = featured_orders["kitchen_load_30m"]

    print("\n=== 30-MINUTE RESTAURANT ORDER COUNT ===")
    print(f"Orders inspected: {len(featured_orders):,}")
    print(f"Missing counts: {load.isna().sum():,}")
    print(f"Minimum count: {load.min()}")
    print(f"Median count: {load.median():.1f}")
    print(f"Maximum count: {load.max()}")

    print("\nCounts use earlier orders in the available dataset.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()