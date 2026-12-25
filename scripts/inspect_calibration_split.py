"""Inspect a chronological development split for calibration."""

import pandas as pd

from orderpulse.data.splits import split_by_date


def show_group(name: str, rows: pd.DataFrame) -> None:
    """Display date range and class counts for one group."""
    print(f"\n{name}")
    print(f"Rows: {len(rows):,}")
    print(f"First date: {rows['order_placed_at'].min().date()}")
    print(f"Last date: {rows['order_placed_at'].max().date()}")
    print(f"Breaches: {int((rows['sla_breach'] == 1).sum()):,}")
    print(f"Non-breaches: {int((rows['sla_breach'] == 0).sum()):,}")


def main() -> None:
    """Split labelled validation rows by whole dates."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    _, validation, _, _ = split_by_date(orders)

    # Match the rows used by the multi-task experiment.
    mask = validation["delay_min"].notna() & validation["sla_breach"].notna()
    validation = validation.loc[mask].copy()

    dates = validation["order_placed_at"].dt.date
    unique_dates = sorted(dates.unique())

    if len(unique_dates) < 2:
        raise ValueError("Need at least two validation dates.")

    midpoint = len(unique_dates) // 2
    calibration_dates = unique_dates[:midpoint]
    check_dates = unique_dates[midpoint:]

    calibration = validation.loc[dates.isin(calibration_dates)]
    check = validation.loc[dates.isin(check_dates)]

    print("\n=== CALIBRATION DEVELOPMENT SPLIT ===")
    show_group("Temperature fitting", calibration)
    show_group("Later calibration check", check)

    print("\nInspection only. No files changed and no test data evaluated.")
    print("Results remain provisional; this is not a final test evaluation.")


if __name__ == "__main__":
    main()
