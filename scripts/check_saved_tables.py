"""Check weather values and keys in the saved preliminary tables."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Read the saved tables and inspect their relationships."""
    orders_path = Path("data/processed/orders_interim.parquet")
    prep_path = Path("data/processed/prep_logs.parquet")
    restaurants_path = Path(
        "data/processed/restaurants_preliminary.parquet"
    )

    for path in [orders_path, prep_path, restaurants_path]:
        if not path.exists():
            print(f"Required file not found: {path}")
            return

    orders = pd.read_parquet(orders_path)
    prep = pd.read_parquet(prep_path)
    restaurants = pd.read_parquet(restaurants_path)

    weather = orders["Weatherconditions"].astype("string")

    # Check the one-to-one order-to-prep relationship.
    prep_check = orders[["ID"]].merge(
        prep[["source_order_id"]],
        left_on="ID",
        right_on="source_order_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    # Check the many-orders-to-one-restaurant relationship.
    restaurant_check = orders[["restaurant_key"]].merge(
        restaurants[["restaurant_key"]],
        on="restaurant_key",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    print("\n=== SAVED TABLES CHECK ===")
    print(f"Orders: {len(orders):,}")
    print(f"Prep-log rows: {len(prep):,}")
    print(f"Restaurant rows: {len(restaurants):,}")

    print(f"Missing weather values: {weather.isna().sum():,}")
    print(
        "Remaining conditions prefixes:",
        weather.str.startswith("conditions ", na=False).sum(),
    )

    print(
        "Orders without a prep-log match:",
        prep_check["_merge"].eq("left_only").sum(),
    )
    print(
        "Orders without a restaurant match:",
        restaurant_check["_merge"].eq("left_only").sum(),
    )

    print("\nKey matches do not prove all table contents are up to date.")
    print("Read-only check: no file was changed.")


if __name__ == "__main__":
    main()