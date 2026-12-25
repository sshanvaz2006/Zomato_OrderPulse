"""Inspect restaurant-to-customer distances."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.features.geo import haversine_distance_km


def main() -> None:
    """Calculate and summarise straight-line delivery distances."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)

    distances = haversine_distance_km(
        valid_orders["Restaurant_latitude"],
        valid_orders["Restaurant_longitude"],
        valid_orders["Delivery_location_latitude"],
        valid_orders["Delivery_location_longitude"],
    )

    print("\n=== DISTANCE INSPECTION ===")
    print(f"Orders inspected: {len(distances):,}")
    print(f"Missing distances: {distances.isna().sum():,}")
    print(f"Shortest distance: {distances.min():.2f} km")
    print(f"Median distance: {distances.median():.2f} km")
    print(f"Longest distance: {distances.max():.2f} km")
    print(f"Orders above 30 km: {(distances > 30).sum():,}")

    print("\nThese are straight-line estimates, not road distances.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()