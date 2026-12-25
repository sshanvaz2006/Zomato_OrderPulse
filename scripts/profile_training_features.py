"""Profile preliminary candidate features using training data only."""

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

from orderpulse.data.splits import split_by_date
from orderpulse.features.model_inputs import select_candidate_features


def main() -> None:
    """Inspect labelled training features without fitting preprocessing."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)

    # Split by date first.
    train, _, _, _ = split_by_date(orders)

    # Keep labelled training orders for this inspection.
    labelled_train = train.loc[train["sla_breach"].notna()].copy()

    features = select_candidate_features(labelled_train)

    print("\n=== TRAINING FEATURE PROFILE ===")
    print(f"Labelled training orders: {len(features):,}")
    print(f"Candidate features: {len(features.columns)}")

    print("\nFeature details:")

    for column in features.columns:
        values = features[column]

        print(f"\n{column}")
        print(f"  Data type: {values.dtype}")
        print(f"  Missing values: {values.isna().sum():,}")
        print(f"  Unique values: {values.nunique():,}")

        if is_numeric_dtype(values) and values.notna().any():
            print(f"  Training median: {values.median():.2f}")

    print("\nOnly the training split was profiled.")
    print("No values were filled and no file was changed.")


if __name__ == "__main__":
    main()