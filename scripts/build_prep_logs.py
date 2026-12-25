"""Build a local preliminary synthetic prep-log table."""

from pathlib import Path

import pandas as pd

from orderpulse.data.enrich import generate_prep_logs
from orderpulse.data.kitchen_notes import add_synthetic_kitchen_notes


def main() -> None:
    """Generate, save and perform a basic read-back check."""
    input_path = Path("data/processed/orders_interim.parquet")
    output_path = Path("data/processed/prep_logs.parquet")

    if not input_path.exists():
        print(f"Interim dataset not found: {input_path}")
        return

    # Avoid overwriting an existing table without checking it first.
    if output_path.exists():
        print(f"Output already exists: {output_path}")
        print("No file was changed. Inspect the existing file first.")
        return

    orders = pd.read_parquet(input_path).reset_index(drop=True)

    if orders["ID"].isna().any() or orders["ID"].duplicated().any():
        raise ValueError("Source order IDs must be present and unique.")

    prep_logs = generate_prep_logs(orders, seed=42)
    prep_logs = add_synthetic_kitchen_notes(prep_logs, seed=42)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prep_logs.to_parquet(output_path, index=False)

    # Read the saved file back and check row count and source IDs.
    saved = pd.read_parquet(output_path)

    if len(saved) != len(orders):
        raise ValueError("Saved prep-log row count does not match orders.")

    expected_ids = orders["ID"].astype("string").reset_index(drop=True)
    saved_ids = saved["source_order_id"].astype("string").reset_index(drop=True)

    if not saved_ids.equals(expected_ids):
        raise ValueError("Saved source order IDs do not match the orders.")

    print("\n=== PRELIMINARY PREP LOGS SAVED ===")
    print(f"Rows saved and read back: {len(saved):,}")
    print(f"Missing food-ready times: {saved['food_ready_at'].isna().sum():,}")
    print("Source order IDs match: Yes")
    print(f"Saved to: {output_path}")

    print("\nTimestamps and notes are synthetic.")
    print("This is not yet the complete PRD prep-log table.")
    print("Do not use these future-derived notes as order-placement inputs.")


if __name__ == "__main__":
    main()