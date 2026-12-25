"""Inspect simulated delay and SLA-breach labels."""

from pathlib import Path

import pandas as pd

from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.labels import add_labels
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta


def main() -> None:
    """Calculate and summarise labels without saving a file."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_orders = pd.read_csv(data_path)
    basic_orders = clean_orders(raw_orders)
    valid_orders, _ = clean_coordinates(basic_orders)

    with_distance = add_distance_feature(valid_orders)
    with_eta = add_promised_eta(with_distance)
    labelled_orders = add_labels(with_eta)

    labels = labelled_orders["sla_breach"]

    breach_count = int(labels.eq(1).sum())
    no_breach_count = int(labels.eq(0).sum())
    missing_count = int(labels.isna().sum())
    labelled_count = breach_count + no_breach_count

    print("\n=== SIMULATED LABEL INSPECTION ===")
    print(f"Orders inspected: {len(labelled_orders):,}")
    print(f"SLA breaches: {breach_count:,}")
    print(f"No SLA breach: {no_breach_count:,}")
    print(f"Missing labels: {missing_count:,}")

    if labelled_count > 0:
        breach_rate = (breach_count / labelled_count) * 100
        print(f"Breach rate among labelled orders: {breach_rate:.2f}%")
    else:
        print("Breach rate: unavailable; no orders have labels.")

    print("\nLabels use the synthetic promised ETA.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()