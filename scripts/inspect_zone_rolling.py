"""Inspect the 60-minute zone order-count feature."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.timestamps import add_timestamps
from orderpulse.data.zones import add_zone_key
from orderpulse.features.zone_rolling import add_zone_order_count


def main() -> None:
    """Summarise earlier zone orders without saving a file."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)
    timestamped_orders = add_timestamps(valid_orders)
    zoned_orders = add_zone_key(timestamped_orders)
    featured_orders = add_zone_order_count(zoned_orders)

    counts = featured_orders["zone_order_count_60m"]

    print("\n=== 60-MINUTE ZONE ORDER COUNT ===")
    print(f"Orders inspected: {len(featured_orders):,}")
    print(f"Missing counts: {counts.isna().sum():,}")
    print(f"Minimum count: {counts.min()}")
    print(f"Median count: {counts.median():.1f}")
    print(f"Maximum count: {counts.max()}")

    print("\nCounts use earlier orders in the available dataset.")
    print("Zones are preliminary geographical grid cells.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()