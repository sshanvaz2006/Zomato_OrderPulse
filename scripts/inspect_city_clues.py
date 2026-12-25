"""Inspect possible location prefixes in delivery-person IDs."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Summarise ID prefixes without assuming they are city names."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    orders = pd.read_csv(data_path)

    rider_ids = (
        orders["Delivery_person_ID"]
        .astype("string")
        .str.strip()
    )

    # Extract letters at the beginning of each ID.
    prefixes = rider_ids.str.extract(r"^([A-Za-z]+)", expand=False)

    print("\n=== POSSIBLE LOCATION PREFIXES ===")
    print(f"Orders inspected: {len(orders):,}")
    print(f"Missing or unmatched prefixes: {prefixes.isna().sum():,}")
    print(f"Unique prefixes: {prefixes.nunique():,}")

    print("\nPrefix counts:")
    print(prefixes.value_counts(dropna=False).to_string())

    print("\nThese are clues only; their meanings are not yet verified.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()