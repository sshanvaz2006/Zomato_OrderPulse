"""Explore provisional delay labels by weather in the training split."""

from pathlib import Path

import pandas as pd

from orderpulse.data.splits import split_by_date


def main() -> None:
    """Display a training-only weather summary without saving a file."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)
    weather = orders["Weatherconditions"].astype("string")

    # Stop if the saved interim file still has the old weather format.
    old_prefixes = weather.str.startswith("conditions ", na=False)

    if old_prefixes.any():
        print("The saved interim file still contains old weather values.")
        print("Complete the weather rebuild and saved-table check first.")
        return

    train, _, _, _ = split_by_date(orders)

    # Use only labelled training rows for this provisional summary.
    labelled = train.loc[train["sla_breach"].notna()].copy()

    labelled["weather_group"] = (
        labelled["Weatherconditions"]
        .astype("string")
        .fillna("Unknown")
    )

    summary = (
        labelled.groupby("weather_group")
        .agg(
            orders=("sla_breach", "size"),
            average_delay_min=("delay_min", "mean"),
            breach_rate=("sla_breach", "mean"),
        )
        .sort_values("orders", ascending=False)
    )

    summary["breach_rate_percent"] = summary["breach_rate"] * 100
    summary = summary.drop(columns=["breach_rate"]).round(2)

    print("\n=== TRAINING WEATHER SUMMARY ===")
    print(f"Labelled training orders: {len(labelled):,}")
    print(summary.to_string())

    print("\nDelay labels are provisional and use synthetic promised ETAs.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()