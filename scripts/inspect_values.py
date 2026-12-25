"""Inspect important values in the raw OrderPulse dataset."""

from pathlib import Path

import pandas as pd


def main():
    """Print date, delivery-time and coordinate checks."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    df = pd.read_csv(data_path)

    print("\n=== DATE CHECK ===")

    order_dates = pd.to_datetime(
        df["Order_Date"].astype("string").str.strip(),
        format="%d-%m-%Y",
        errors="coerce",
    )

    print(f"First date: {order_dates.min().date()}")
    print(f"Last date: {order_dates.max().date()}")
    print(f"Invalid or missing dates: {order_dates.isna().sum()}")

    print("\n=== DELIVERY-TIME CHECK ===")

    delivery_text = df["Time_taken(min)"].astype("string")
    delivery_minutes = pd.to_numeric(
        delivery_text.str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )

    print(f"Shortest delivery: {delivery_minutes.min()} minutes")
    print(f"Longest delivery: {delivery_minutes.max()} minutes")
    print(f"Invalid or missing values: {delivery_minutes.isna().sum()}")

    print("\n=== COORDINATE CHECK ===")

    coordinate_columns = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]

    for column in coordinate_columns:
        values = pd.to_numeric(df[column], errors="coerce")

        print(
            f"{column}: "
            f"zero={(values == 0).sum()}, "
            f"negative={(values < 0).sum()}, "
            f"invalid={values.isna().sum()}"
        )

    print("\nInspection complete. The original CSV was not modified.")


if __name__ == "__main__":
    main()