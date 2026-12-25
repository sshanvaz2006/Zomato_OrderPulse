"""Create order and pickup timestamps for OrderPulse."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates


def add_timestamps(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with order and pickup timestamps."""
    result = orders.copy()

    # Order_Date was converted to a date type by clean_orders().
    order_date = result["Order_Date"].dt.normalize()

    order_time = pd.to_timedelta(
        result["Time_Orderd"],
        errors="coerce",
    )

    pickup_time = pd.to_timedelta(
        result["Time_Order_picked"],
        errors="coerce",
    )

    # A time of day must be at least 00:00 and less than 24 hours.
    one_day = pd.Timedelta("1 day")
    zero_seconds = pd.Timedelta("0 seconds")

    order_time = order_time.where(order_time.ge(zero_seconds) & order_time.lt(one_day))

    pickup_time = pickup_time.where(pickup_time.ge(zero_seconds) & pickup_time.lt(one_day))

    placed_at = order_date + order_time
    picked_up_at = order_date + pickup_time

    # Without an order timestamp, we cannot reliably infer the pickup day.
    picked_up_at = picked_up_at.where(placed_at.notna())

    # If pickup appears earlier, it happened on the following day.
    rollover = picked_up_at.notna() & (picked_up_at < placed_at)
    picked_up_at = picked_up_at + pd.to_timedelta(
        rollover.astype(int),
        unit="D",
    )

    # The project document specifies India local time.
    result["order_placed_at"] = placed_at.dt.tz_localize("Asia/Kolkata")
    result["picked_up_at"] = picked_up_at.dt.tz_localize("Asia/Kolkata")

    return result


def main() -> None:
    """Check timestamp creation without saving a file."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)
    timestamped_orders = add_timestamps(valid_orders)

    print("\n=== TIMESTAMP CLEANING SUMMARY ===")
    print(f"Input rows: {len(valid_orders):,}")
    print(f"Returned rows: {len(timestamped_orders):,}")
    print(
        "Missing order timestamps:",
        timestamped_orders["order_placed_at"].isna().sum(),
    )
    print(
        "Missing pickup timestamps:",
        timestamped_orders["picked_up_at"].isna().sum(),
    )

    reversed_times = timestamped_orders["picked_up_at"].notna() & (
        timestamped_orders["picked_up_at"] < timestamped_orders["order_placed_at"]
    )

    print(f"Pickup timestamps before order: {reversed_times.sum():,}")
    print("\nThe original CSV was not changed.")
    print("No cleaned file was saved in this step.")


if __name__ == "__main__":
    main()
