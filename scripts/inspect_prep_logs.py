"""Inspect preliminary synthetic prep-log timestamps."""

from pathlib import Path

import pandas as pd

from orderpulse.data.enrich import generate_prep_logs


def main() -> None:
    """Generate and inspect prep timestamps without saving them."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path).reset_index(drop=True)
    prep = generate_prep_logs(orders, seed=42)

    placed = orders["order_placed_at"]
    pickup = orders["picked_up_at"]
    accepted = prep["accepted_at"]
    ready = prep["food_ready_at"]

    valid_source = (
        placed.notna()
        & pickup.notna()
        & pickup.ge(placed)
    )

    simulated_missing = valid_source & ready.isna()
    valid_source_count = int(valid_source.sum())

    if valid_source_count > 0:
        missing_percent = (
            simulated_missing.sum() / valid_source_count * 100
        )
    else:
        missing_percent = 0.0

    acceptance_before_order = (
        accepted.notna()
        & placed.notna()
        & accepted.lt(placed)
    )

    ready_before_acceptance = (
        ready.notna()
        & accepted.notna()
        & ready.lt(accepted)
    )

    ready_after_pickup = (
        ready.notna()
        & pickup.notna()
        & ready.gt(pickup)
    )

    print("\n=== SYNTHETIC PREP-LOG INSPECTION ===")
    print(f"Orders inspected: {len(orders):,}")
    print(f"Prep-log rows generated: {len(prep):,}")
    print(f"Rows with valid source timestamps: {valid_source_count:,}")
    print(f"Missing accepted times: {accepted.isna().sum():,}")
    print(f"Missing food-ready times: {ready.isna().sum():,}")
    print(
        "Missing food-ready times among valid source rows:",
        f"{missing_percent:.2f}%",
    )
    print(f"Acceptance before order: {acceptance_before_order.sum():,}")
    print(f"Food ready before acceptance: {ready_before_acceptance.sum():,}")
    print(f"Food ready after pickup: {ready_after_pickup.sum():,}")

    print("\nThese prep timestamps are synthetic.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()