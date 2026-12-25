"""Inspect the preliminary synthetic restaurants table."""

from pathlib import Path

import pandas as pd

from orderpulse.data.restaurants import generate_restaurants


def main() -> None:
    """Generate restaurants and check their relationship to orders."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)
    restaurants = generate_restaurants(orders, seed=42)

    # Each order should match at most one restaurant record.
    joined = orders[["restaurant_key"]].merge(
        restaurants[["restaurant_key"]],
        on="restaurant_key",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = joined["_merge"].eq("left_only").sum()

    print("\n=== SYNTHETIC RESTAURANTS INSPECTION ===")
    print(f"Orders inspected: {len(orders):,}")
    print(f"Restaurant records generated: {len(restaurants):,}")
    print(f"Duplicate restaurant keys: {restaurants['restaurant_key'].duplicated().sum():,}")
    print(f"Orders without a restaurant match: {unmatched:,}")

    print("\nSynthetic cuisine counts:")
    print(restaurants["cuisine_primary"].value_counts().to_string())

    print("\nRestaurant attributes are simulated placeholders.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()