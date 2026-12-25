"""Build a local preliminary synthetic restaurants table."""

from pathlib import Path

import pandas as pd

from orderpulse.data.restaurants import generate_restaurants


def main() -> None:
    """Generate, save and check the preliminary restaurant records."""
    input_path = Path("data/processed/orders_interim.parquet")
    output_path = Path("data/processed/restaurants_preliminary.parquet")

    if not input_path.exists():
        print(f"Interim dataset not found: {input_path}")
        return

    # Avoid overwriting an existing file without checking it first.
    if output_path.exists():
        print(f"Output already exists: {output_path}")
        print("No file was changed. Inspect the existing file first.")
        return

    orders = pd.read_parquet(input_path)
    restaurants = generate_restaurants(orders, seed=42)

    if restaurants["restaurant_key"].isna().any():
        raise ValueError("A restaurant key is missing.")

    if restaurants["restaurant_key"].duplicated().any():
        raise ValueError("Restaurant keys must be unique.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    restaurants.to_parquet(output_path, index=False)

    # Read back the saved file and check its restaurant keys.
    saved = pd.read_parquet(output_path)

    expected_keys = set(restaurants["restaurant_key"].astype("string"))
    saved_keys = set(saved["restaurant_key"].astype("string"))

    if len(saved) != len(restaurants) or saved_keys != expected_keys:
        raise ValueError("The saved restaurant records did not match.")

    print("\n=== PRELIMINARY RESTAURANTS SAVED ===")
    print(f"Restaurant records saved and read back: {len(saved):,}")
    print(f"Duplicate restaurant keys: {saved['restaurant_key'].duplicated().sum():,}")
    print("Restaurant keys match: Yes")
    print(f"Saved to: {output_path}")

    print("\nAttributes are synthetic placeholders.")
    print("The table still needs final PRD IDs and schema review.")


if __name__ == "__main__":
    main()