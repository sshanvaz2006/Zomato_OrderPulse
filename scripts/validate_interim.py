"""Run preliminary validation on the saved interim dataset."""

from pathlib import Path

import pandas as pd

from orderpulse.data.validation import validate_orders


def main() -> None:
    """Display data-quality counts without changing the saved file."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)
    results = validate_orders(orders)

    print("\n=== INTERIM DATA VALIDATION ===")

    for check, count in results.items():
        print(f"{check}: {count:,}")

    print("\nValidation only: no file was changed or saved.")
    print("These checks do not cover every possible data issue.")


if __name__ == "__main__":
    main()