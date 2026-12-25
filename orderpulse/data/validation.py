"""Preliminary validation checks for cleaned OrderPulse orders."""

import pandas as pd

REQUIRED_COLUMNS = [
    "ID",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
    "order_placed_at",
    "picked_up_at",
    "sla_breach",
]


def validate_orders(orders: pd.DataFrame) -> dict[str, int]:
    """Count selected data-quality issues without changing the input."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in orders.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    ids = orders["ID"].astype("string").str.strip()
    missing_ids = ids.isna() | ids.eq("").fillna(False)

    # Count every row involved in a duplicate non-missing ID.
    duplicate_ids = ~missing_ids & ids.duplicated(keep=False)

    restaurant_lat = pd.to_numeric(
        orders["Restaurant_latitude"],
        errors="coerce",
    )
    restaurant_lon = pd.to_numeric(
        orders["Restaurant_longitude"],
        errors="coerce",
    )
    delivery_lat = pd.to_numeric(
        orders["Delivery_location_latitude"],
        errors="coerce",
    )
    delivery_lon = pd.to_numeric(
        orders["Delivery_location_longitude"],
        errors="coerce",
    )

    coordinates_valid = (
        restaurant_lat.between(6, 38)
        & restaurant_lon.between(68, 98)
        & delivery_lat.between(6, 38)
        & delivery_lon.between(68, 98)
    )

    placed = orders["order_placed_at"]
    pickup = orders["picked_up_at"]

    pickup_before_order = placed.notna() & pickup.notna() & pickup.lt(placed)

    labels = orders["sla_breach"]
    invalid_labels = labels.notna() & ~labels.isin([0, 1])

    return {
        "total_rows": len(orders),
        "missing_id_rows": int(missing_ids.sum()),
        "duplicate_id_rows": int(duplicate_ids.sum()),
        "invalid_coordinate_rows": int((~coordinates_valid).sum()),
        "missing_order_timestamp_rows": int(placed.isna().sum()),
        "pickup_before_order_rows": int(pickup_before_order.sum()),
        "invalid_sla_label_rows": int(invalid_labels.sum()),
    }
