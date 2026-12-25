"""Inspect temporary restaurant grouping keys."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.restaurant_keys import add_restaurant_key


def main() -> None:
    """Count restaurant groups without saving or changing data."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)
    grouped_orders = add_restaurant_key(valid_orders)

    keys = grouped_orders["restaurant_key"]
    group_sizes = keys.value_counts()

    print("\n=== RESTAURANT GROUP INSPECTION ===")
    print(f"Orders inspected: {len(grouped_orders):,}")
    print(f"Missing restaurant keys: {keys.isna().sum():,}")
    print(f"Unique restaurant keys: {keys.nunique():,}")

    if not group_sizes.empty:
        print(f"Smallest group: {group_sizes.min():,} orders")
        print(f"Largest group: {group_sizes.max():,} orders")

    print("\nKeys are temporary and based on coordinates.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()