"""Compare delivery-person ID prefixes with restaurant coordinates."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates


def main() -> None:
    """Summarise restaurant coordinates for each ID prefix."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)

    inspected = valid_orders.copy()

    inspected["id_prefix"] = (
        inspected["Delivery_person_ID"]
        .astype("string")
        .str.strip()
        .str.extract(r"^([A-Za-z]+)", expand=False)
    )

    summary = (
        inspected.groupby("id_prefix", dropna=False)
        .agg(
            orders=("id_prefix", "size"),
            median_latitude=("Restaurant_latitude", "median"),
            median_longitude=("Restaurant_longitude", "median"),
            min_latitude=("Restaurant_latitude", "min"),
            max_latitude=("Restaurant_latitude", "max"),
        )
        .round(3)
    )

    print("\n=== PREFIX AND COORDINATE INSPECTION ===")
    print(f"Orders inspected: {len(inspected):,}")
    print(f"Prefixes found: {inspected['id_prefix'].nunique():,}")
    print(f"Missing prefixes: {inspected['id_prefix'].isna().sum():,}")

    print("\nCoordinate summary by prefix:")
    print(summary.to_string())

    print("\nCoordinates and prefixes are clues, not confirmed city labels.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()