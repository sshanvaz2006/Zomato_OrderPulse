"""Build a local interim OrderPulse dataset for further development."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.labels import add_labels
from orderpulse.data.restaurant_keys import add_restaurant_key
from orderpulse.data.timestamps import add_timestamps
from orderpulse.data.zones import add_zone_key
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta
from orderpulse.features.rolling import add_kitchen_load
from orderpulse.features.temporal import add_temporal_features
from orderpulse.features.zone_rolling import add_zone_order_count


def main() -> None:
    """Build and save the current interim data as a Parquet file."""
    input_path = Path("data/raw/orders_base.csv")
    output_path = Path("data/processed/orders_interim.parquet")

    if not input_path.exists():
        print(f"Dataset not found: {input_path}")
        return

    raw = pd.read_csv(input_path)

    orders = clean_orders(raw)
    orders, coordinate_summary = clean_coordinates(orders)
    orders = add_timestamps(orders)
    orders = add_restaurant_key(orders)
    orders = add_zone_key(orders)
    orders = add_distance_feature(orders)
    orders = add_promised_eta(orders)
    orders = add_labels(orders)
    orders = add_temporal_features(orders)
    orders = add_kitchen_load(orders)
    orders = add_zone_order_count(orders)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    orders.to_parquet(output_path, index=False)

    print("\n=== INTERIM DATASET BUILT ===")
    print(f"Raw rows: {len(raw):,}")
    print(f"Rows excluded by coordinate check: {coordinate_summary['invalid_rows']:,}")
    print(f"Rows saved: {len(orders):,}")
    print(f"Missing order timestamps: {orders['order_placed_at'].isna().sum():,}")
    print(f"Missing SLA labels: {orders['sla_breach'].isna().sum():,}")
    print(f"Saved to: {output_path}")

    print("\nThe original CSV was not changed.")
    print("This interim file includes outcomes and is not model-ready.")


if __name__ == "__main__":
    main()