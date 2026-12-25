"""Time the currently implemented OrderPulse data steps."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.labels import add_labels
from orderpulse.data.memory import optimise_memory
from orderpulse.data.restaurant_keys import add_restaurant_key
from orderpulse.data.timestamps import add_timestamps
from orderpulse.data.zones import add_zone_key
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta
from orderpulse.features.rolling import add_kitchen_load
from orderpulse.features.temporal import add_temporal_features
from orderpulse.features.zone_rolling import add_zone_order_count


def main() -> None:
    """Time the current in-memory steps, including reading the raw CSV."""
    input_path = Path("data/raw/orders_base.csv")

    if not input_path.exists():
        print(f"Dataset not found: {input_path}")
        return

    start = perf_counter()

    raw = pd.read_csv(input_path)
    orders = clean_orders(raw)
    orders, _ = clean_coordinates(orders)
    orders = add_timestamps(orders)
    orders = add_restaurant_key(orders)
    orders = add_zone_key(orders)
    orders = add_distance_feature(orders)
    orders = add_promised_eta(orders)
    orders = add_labels(orders)
    orders = add_temporal_features(orders)
    orders = add_kitchen_load(orders)
    orders = add_zone_order_count(orders)
    orders = optimise_memory(orders)

    elapsed = perf_counter() - start

    print("\n=== CURRENT PIPELINE BENCHMARK ===")
    print(f"Raw rows read: {len(raw):,}")
    print(f"Rows after coordinate cleaning: {len(orders):,}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    print("\nThis measures only the currently implemented steps.")
    print("It does not include the complete six-table pipeline or peak RAM.")
    print("No output file was saved.")


if __name__ == "__main__":
    main()