"""Inspect preliminary grid zones and delivery-person ID prefixes."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.zones import add_zone_key


def main() -> None:
    """Summarise grid zones without saving or changing the raw data."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)
    zoned_orders = add_zone_key(valid_orders)

    prefix = (
        zoned_orders["Delivery_person_ID"]
        .astype("string")
        .str.strip()
        .str.extract(r"^([A-Za-z]+)", expand=False)
    )

    inspected = zoned_orders.copy()
    inspected["id_prefix"] = prefix

    # Count how many prefixes appear within each geographical grid cell.
    prefixes_per_zone = (
        inspected.groupby("zone_key")["id_prefix"]
        .nunique()
    )

    # Count distinct combinations without claiming the prefix is a city.
    prefix_zone_pairs = (
        inspected[["id_prefix", "zone_key"]]
        .dropna()
        .drop_duplicates()
    )

    print("\n=== PRELIMINARY ZONE INSPECTION ===")
    print(f"Orders inspected: {len(inspected):,}")
    print(f"Missing zone keys: {inspected['zone_key'].isna().sum():,}")
    print(f"Unique grid zones: {inspected['zone_key'].nunique():,}")
    print(f"Unique prefix-zone pairs: {len(prefix_zone_pairs):,}")
    print(
        "Grid zones shared by multiple prefixes:",
        f"{prefixes_per_zone.gt(1).sum():,}",
    )

    print("\nGrid zones and prefixes are preliminary grouping clues.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()