"""Measure memory optimisation on the interim OrderPulse dataset."""

from pathlib import Path

import pandas as pd

from orderpulse.data.memory import memory_bytes, optimise_memory


def main() -> None:
    """Compare memory before and after optimisation on the same data."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)

    before_bytes = memory_bytes(orders)
    optimised_orders = optimise_memory(orders)
    after_bytes = memory_bytes(optimised_orders)

    before_mb = before_bytes / (1024 * 1024)
    after_mb = after_bytes / (1024 * 1024)

    if before_bytes > 0:
        saving_percent = (before_bytes - after_bytes) / before_bytes * 100
    else:
        saving_percent = 0.0

    print("\n=== MEMORY OPTIMISATION INSPECTION ===")
    print(f"Rows inspected: {len(orders):,}")
    print(f"Memory before: {before_mb:.2f} MB")
    print(f"Memory after: {after_mb:.2f} MB")
    print(f"Memory reduction: {saving_percent:.2f}%")

    if saving_percent >= 60:
        print("The interim DataFrame reached the 60% reduction target.")
    else:
        print("The interim DataFrame has not yet reached the 60% target.")

    print("\nInspection only: the saved Parquet file was not changed.")


if __name__ == "__main__":
    main()