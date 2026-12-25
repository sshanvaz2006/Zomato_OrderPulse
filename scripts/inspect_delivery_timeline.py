"""Inspect an assumed delivery timeline before generating rider pings."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Check pickup against an estimated delivery timestamp."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)

    placed = orders["order_placed_at"]
    pickup = orders["picked_up_at"]

    delivery_minutes = pd.to_numeric(
        orders["Time_taken(min)"],
        errors="coerce",
    )

    # Inspection assumption: delivery duration starts at order placement.
    estimated_delivery = placed + pd.to_timedelta(
        delivery_minutes,
        unit="min",
        errors="coerce",
    )

    complete = (
        placed.notna()
        & pickup.notna()
        & estimated_delivery.notna()
    )

    pickup_after_delivery = complete & pickup.gt(estimated_delivery)
    pickup_at_delivery = complete & pickup.eq(estimated_delivery)
    usable_timeline = complete & pickup.le(estimated_delivery)

    after_pickup_minutes = (
        estimated_delivery[usable_timeline]
        - pickup[usable_timeline]
    ).dt.total_seconds() / 60

    print("\n=== ASSUMED DELIVERY TIMELINE INSPECTION ===")
    print(f"Orders inspected: {len(orders):,}")
    print(f"Rows with complete timestamps: {complete.sum():,}")
    print(f"Pickup after estimated delivery: {pickup_after_delivery.sum():,}")
    print(f"Pickup at estimated delivery: {pickup_at_delivery.sum():,}")
    print(f"Timelines with pickup no later than delivery: {usable_timeline.sum():,}")

    if not after_pickup_minutes.empty:
        print(
            "Median assumed time after pickup:",
            f"{after_pickup_minutes.median():.1f} minutes",
        )

    print("\nDelivery-time origin is an assumption to verify.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()