"""Inspect order and pickup times before timestamp cleaning."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates


def main() -> None:
    """Display missing times and possible midnight rollovers."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)

    order_time = pd.to_timedelta(
        valid_orders["Time_Orderd"],
        errors="coerce",
    )

    pickup_time = pd.to_timedelta(
        valid_orders["Time_Order_picked"],
        errors="coerce",
    )

    # These may be midnight rollovers, but need validation.
    possible_rollover = (
        order_time.notna()
        & pickup_time.notna()
        & (pickup_time < order_time)
    )

    print("\n=== TIMESTAMP INSPECTION ===")
    print(f"Coordinate-valid rows: {len(valid_orders):,}")
    print(f"Missing or invalid order times: {order_time.isna().sum():,}")
    print(f"Missing or invalid pickup times: {pickup_time.isna().sum():,}")
    print(f"Possible midnight rollovers: {possible_rollover.sum():,}")

    print("\nInspection only: no timestamps or files were changed.")


if __name__ == "__main__":
    main()