"""Create a time-based split for OrderPulse orders."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.timestamps import add_timestamps


def split_by_date(
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split orders by date and return rows without timestamps separately."""
    excluded = orders.loc[orders["order_placed_at"].isna()].copy()
    eligible = orders.loc[orders["order_placed_at"].notna()].copy()

    # Use whole dates so one date cannot appear in multiple splits.
    dates = eligible["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())

    if len(unique_dates) < 3:
        raise ValueError("At least three unique dates are needed for the split.")

    number_of_dates = len(unique_dates)

    train_end = max(1, int(number_of_dates * 0.70))
    validation_end = max(train_end + 1, int(number_of_dates * 0.85))
    validation_end = min(validation_end, number_of_dates - 1)

    train_dates = unique_dates[:train_end]
    validation_dates = unique_dates[train_end:validation_end]
    test_dates = unique_dates[validation_end:]

    train = eligible.loc[dates.isin(train_dates)].copy()
    validation = eligible.loc[dates.isin(validation_dates)].copy()
    test = eligible.loc[dates.isin(test_dates)].copy()

    return train, validation, test, excluded


def show_split(name: str, orders: pd.DataFrame) -> None:
    """Print the row count and date range for one split."""
    first_date = orders["order_placed_at"].min().date()
    last_date = orders["order_placed_at"].max().date()

    print(f"{name}: {len(orders):,} rows | {first_date} to {last_date}")


def main() -> None:
    """Inspect the time-based split without saving files."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    coordinate_orders, _ = clean_coordinates(basic_orders)
    timestamped_orders = add_timestamps(coordinate_orders)

    train, validation, test, excluded = split_by_date(timestamped_orders)

    print("\n=== TIME-BASED SPLIT ===")
    show_split("Training", train)
    show_split("Validation", validation)
    show_split("Test", test)
    print(f"Excluded because order timestamp is missing: {len(excluded):,}")
    print(f"Total accounted for: {len(train) + len(validation) + len(test) + len(excluded):,}")

    print("\nInspection only: no split files were saved.")
    print("The original CSV was not changed.")


if __name__ == "__main__":
    main()
