"""Coordinate validation and sign repair for OrderPulse."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders

COORDINATE_COLUMNS = [
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
]


def clean_coordinates(
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return valid orders and a summary of coordinate changes."""
    cleaned = orders.copy()

    coordinates = cleaned[COORDINATE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    has_negative = coordinates.lt(0).any(axis=1)

    # Try repairing negative coordinate signs.
    repaired = coordinates.abs()

    restaurant_valid = repaired["Restaurant_latitude"].between(6, 38) & repaired[
        "Restaurant_longitude"
    ].between(68, 98)

    delivery_valid = repaired["Delivery_location_latitude"].between(6, 38) & repaired[
        "Delivery_location_longitude"
    ].between(68, 98)

    valid = restaurant_valid & delivery_valid

    summary = {
        "input_rows": len(cleaned),
        "sign_fixed_rows": int((valid & has_negative).sum()),
        "invalid_rows": int((~valid).sum()),
        "valid_rows": int(valid.sum()),
    }

    # Keep only valid rows in this returned copy.
    cleaned = cleaned.loc[valid].copy()
    cleaned[COORDINATE_COLUMNS] = repaired.loc[valid]

    return cleaned, summary


def main() -> None:
    """Run a coordinate-cleaning check without saving any files."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, summary = clean_coordinates(basic_orders)

    print("\n=== COORDINATE CLEANING SUMMARY ===")
    print(f"Input rows: {summary['input_rows']:,}")
    print(f"Rows with signs fixed: {summary['sign_fixed_rows']:,}")
    print(f"Invalid rows excluded: {summary['invalid_rows']:,}")
    print(f"Valid rows returned: {summary['valid_rows']:,}")
    print(f"Returned DataFrame rows: {len(valid_orders):,}")

    print("\nThe original CSV was not changed.")
    print("No cleaned file was saved in this step.")


if __name__ == "__main__":
    main()
