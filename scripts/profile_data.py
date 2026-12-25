"""Inspect the raw OrderPulse dataset without changing it."""

from pathlib import Path

import pandas as pd


def main():
    """Print a basic profile of the order dataset."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        print("Check that orders_base.csv is inside data/raw.")
        return

    # Read the original file; nothing is written back to it.
    df = pd.read_csv(data_path)

    print("\n=== ORDERPULSE DATA PROFILE ===")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"Memory used: {memory_mb:.2f} MB")

    print("\n=== COLUMN DETAILS ===")

    for column in df.columns:
        values = df[column]

        # Treat blank text and text written as 'NaN' as missing.
        cleaned = values.astype("string").str.strip()
        cleaned = cleaned.replace({"": pd.NA, "NaN": pd.NA})

        print(
            f"{column}: "
            f"type={values.dtype}, "
            f"missing={cleaned.isna().sum()}, "
            f"unique={cleaned.nunique()}"
        )

    print("\nProfile complete. The original CSV was not modified.")


if __name__ == "__main__":
    main()