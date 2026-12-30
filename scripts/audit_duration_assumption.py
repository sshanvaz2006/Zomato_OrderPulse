"""Audit a provisional delivery-duration assumption on development data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.data.label_quality import add_duration_quality_flags
from orderpulse.data.splits import split_by_date

SOURCE = Path("data/processed/orders_interim.parquet")
OUTPUT = Path("reports/duration_assumption_development.json")


def audit(frame: pd.DataFrame) -> dict[str, int]:
    """Compare pickup timing with duration under a placement-start assumption."""
    required = {"order_placed_at", "picked_up_at", "Time_taken(min)"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    duration = pd.to_numeric(frame["Time_taken(min)"], errors="coerce")
    elapsed = (
        frame["picked_up_at"] - frame["order_placed_at"]
    ).dt.total_seconds() / 60

    valid = (
        elapsed.notna()
        & duration.notna()
        & np.isfinite(elapsed)
        & np.isfinite(duration)
        & elapsed.ge(0)
        & duration.ge(0)
    )

    return {
        "rows": len(frame),
        "missing_order_timestamp": int(frame["order_placed_at"].isna().sum()),
        "missing_pickup_timestamp": int(frame["picked_up_at"].isna().sum()),
        "unusable_or_negative_values": int((~valid).sum()),
        "comparable_rows": int(valid.sum()),
        "pickup_after_assumed_delivery": int((valid & elapsed.gt(duration)).sum()),
        "pickup_equal_to_assumed_delivery": int((valid & elapsed.eq(duration)).sum()),
    }


def summarize_flags(frame: pd.DataFrame) -> dict[str, int]:
    """Count flags and check agreement with the independent audit counts."""
    flagged = add_duration_quality_flags(frame)
    counts = flagged["duration_assumption_quality"].value_counts()

    summary = {
        name: int(counts.get(name, 0))
        for name in (
            "UNASSESSED",
            "NO_TIMING_CONFLICT_DETECTED",
            "PICKUP_EQUALS_ASSUMED_DELIVERY",
            "PICKUP_AFTER_ASSUMED_DELIVERY",
        )
    }

    existing = audit(frame)
    if (
        summary["UNASSESSED"] != existing["unusable_or_negative_values"]
        or summary["PICKUP_EQUALS_ASSUMED_DELIVERY"]
        != existing["pickup_equal_to_assumed_delivery"]
        or summary["PICKUP_AFTER_ASSUMED_DELIVERY"]
        != existing["pickup_after_assumed_delivery"]
        or sum(summary.values()) != len(frame)
    ):
        raise ValueError("Quality flags do not agree with audit counts")

    return summary


def main() -> None:
    """Check train and validation only; do not save data or model artifacts."""
    if OUTPUT.exists():
        raise FileExistsError("Report exists; refusing to overwrite")

    orders = pd.read_parquet(SOURCE)
    train, validation, _, _ = split_by_date(orders)

    report = {
        "scope": "training and validation data; reserved test excluded",
        "assumption": (
            "Hypothetical: Time_taken(min) measures elapsed time from order "
            "placement to delivery. This source definition is unconfirmed."
        ),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "train": audit(train),
        "validation": audit(validation),
        "train_quality_flags": summarize_flags(train),
        "validation_quality_flags": summarize_flags(validation),
        "limitations": (
            "A mismatch under this assumption does not prove a source error: "
            "the duration may start at a different event. Equal timestamps may "
            "also reflect rounding. This check does not establish correct labels "
            "or feature availability."
        ),
    }

    with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(json.dumps(report, indent=2))
    print("Saved:", OUTPUT)
    print("No model was trained and the reserved test split was not evaluated.")


if __name__ == "__main__":
    main()
