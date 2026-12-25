"""Verify the locally saved interim OrderPulse dataset."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Read the interim Parquet file and display key checks."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)

    required_columns = [
        "order_placed_at",
        "restaurant_key",
        "zone_key",
        "distance_km",
        "promised_eta_min",
        "delay_min",
        "sla_breach",
        "kitchen_load_30m",
        "zone_order_count_60m",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in orders.columns
    ]

    print("\n=== INTERIM DATASET VERIFICATION ===")
    print(f"Rows read: {len(orders):,}")
    print(f"Columns read: {len(orders.columns)}")
    print(f"Missing required columns: {missing_columns}")
    print(f"Order timestamp type: {orders['order_placed_at'].dtype}")
    print(f"Missing order timestamps: {orders['order_placed_at'].isna().sum():,}")
    print(f"Missing SLA labels: {orders['sla_breach'].isna().sum():,}")
    print(f"Missing zone counts: {orders['zone_order_count_60m'].isna().sum():,}")

    print("\nVerification only: no file was changed.")
    print("The interim dataset is not yet model-ready.")


if __name__ == "__main__":
    main()