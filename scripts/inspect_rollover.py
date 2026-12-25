"""Inspect possible midnight-rollover time gaps."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates


def main() -> None:
    """Summarise gaps after the proposed midnight correction."""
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

    rollover = (
        order_time.notna()
        & pickup_time.notna()
        & (pickup_time < order_time)
    )

    # Calculate the gap if pickup happened on the following day.
    gaps = (
        pickup_time[rollover]
        + pd.Timedelta(days=1)
        - order_time[rollover]
    )

    gap_minutes = gaps.dt.total_seconds() / 60

    print("\n=== POSSIBLE MIDNIGHT ROLLOVERS ===")
    print(f"Possible rollovers: {rollover.sum():,}")
    print(f"Gaps of 120 minutes or less: {(gap_minutes <= 120).sum():,}")
    print(f"Gaps above 120 minutes: {(gap_minutes > 120).sum():,}")

    if not gap_minutes.empty:
        print(f"Shortest gap: {gap_minutes.min():.0f} minutes")
        print(f"Longest gap: {gap_minutes.max():.0f} minutes")

    print("\nInspection only: no data or files were changed.")


if __name__ == "__main__":
    main()