"""Inspect coordinate issues without modifying the dataset."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Count rows affected by the proposed coordinate rules."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    df = pd.read_csv(data_path)

    coordinate_columns = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]

    # Convert coordinate values to numbers for the inspection.
    coordinates = df[coordinate_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    has_zero = coordinates.eq(0).any(axis=1)
    has_negative = coordinates.lt(0).any(axis=1)

    # Proposed repair: try the absolute value of each coordinate.
    repaired = coordinates.abs()

    restaurant_in_box = (
        repaired["Restaurant_latitude"].between(6, 38)
        & repaired["Restaurant_longitude"].between(68, 98)
    )

    delivery_in_box = (
        repaired["Delivery_location_latitude"].between(6, 38)
        & repaired["Delivery_location_longitude"].between(68, 98)
    )

    both_in_box = restaurant_in_box & delivery_in_box

    valid_unchanged = both_in_box & ~has_negative
    valid_after_sign_fix = both_in_box & has_negative
    invalid_after_check = ~both_in_box

    print("\n=== COORDINATE INSPECTION ===")
    print(f"Total rows: {len(df):,}")
    print(f"Rows with at least one zero coordinate: {has_zero.sum():,}")
    print(f"Rows already within the box: {valid_unchanged.sum():,}")
    print(
        "Rows within the box after a sign fix:",
        f"{valid_after_sign_fix.sum():,}",
    )
    print(
        "Rows still outside the box or invalid:",
        f"{invalid_after_check.sum():,}",
    )

    print("\nThis was an inspection only.")
    print("No coordinates were changed and no rows were removed.")


if __name__ == "__main__":
    main()