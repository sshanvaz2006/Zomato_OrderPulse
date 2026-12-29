"""Check preliminary rolling-feature consistency on development data."""

import json

import pandas as pd

from orderpulse.data.splits import split_by_date
from orderpulse.features.rolling import add_kitchen_load
from orderpulse.features.zone_rolling import add_zone_order_count

FEATURES = ("kitchen_load_30m", "zone_order_count_60m")


def recompute(frame: pd.DataFrame) -> pd.DataFrame:
    """Recalculate both rolling counts without changing input rows."""
    return add_zone_order_count(add_kitchen_load(frame))


def mismatch_count(left: pd.Series, right: pd.Series) -> int:
    """Count differences while treating two missing values as equal."""
    left_values = left.reset_index(drop=True).astype("Int64")
    right_values = right.reset_index(drop=True).astype("Int64")
    equal = left_values.eq(right_values) | (left_values.isna() & right_values.isna())
    return int((~equal.fillna(False)).sum())


def audit(frame: pd.DataFrame) -> dict[str, object]:
    """Compare saved counts and check invariance to one future event."""
    required = {
        "restaurant_key",
        "zone_key",
        "order_placed_at",
        *FEATURES,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    base = frame.reset_index(drop=True).copy()
    valid_time = base["order_placed_at"].notna()

    if not valid_time.any():
        raise ValueError("At least one timestamp is required")

    recalculated = recompute(base)

    future = base.loc[valid_time].iloc[[0]].copy()
    future["order_placed_at"] = (
        base.loc[valid_time, "order_placed_at"].max() + pd.Timedelta(days=1)
    )

    extended = pd.concat([base, future], ignore_index=True)
    recalculated_with_future = recompute(extended).iloc[: len(base)]

    return {
        "rows_checked": len(base),
        "missing_timestamps": int(base["order_placed_at"].isna().sum()),
        "saved_vs_recomputed_mismatches": {
            feature: mismatch_count(base[feature], recalculated[feature])
            for feature in FEATURES
        },
        "changed_after_future_event": {
            feature: mismatch_count(
                recalculated[feature],
                recalculated_with_future[feature],
            )
            for feature in FEATURES
        },
        "limitations": (
            "This is a development-data consistency and one-event invariance "
            "check. It does not prove source availability at prediction time "
            "or establish zero leakage."
        ),
    }


def main() -> None:
    """Audit training and validation events; leave test events out."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)
    development = pd.concat([train, validation], ignore_index=True)

    print("Auditing training and validation rolling features...", flush=True)
    print(json.dumps(audit(development), indent=2))
    print("Reserved test split was not included in the audit.")


if __name__ == "__main__":
    main()
