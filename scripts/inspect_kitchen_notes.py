"""Inspect synthetic kitchen notes on the interim dataset."""

from pathlib import Path

import pandas as pd

from orderpulse.data.enrich import generate_prep_logs
from orderpulse.data.kitchen_notes import (
    DELAY_NOTES,
    LONG_PREP_MINUTES,
    ROUTINE_NOTES,
    UNAVAILABLE_NOTE,
    add_synthetic_kitchen_notes,
)


def main() -> None:
    """Generate and summarise synthetic notes without saving them."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    orders = pd.read_parquet(data_path)
    prep_logs = generate_prep_logs(orders, seed=42)
    prep_with_notes = add_synthetic_kitchen_notes(prep_logs, seed=42)

    notes = prep_with_notes["kitchen_note"]

    print("\n=== SYNTHETIC KITCHEN-NOTE INSPECTION ===")
    print(f"Prep rows inspected: {len(prep_with_notes):,}")
    print(f"Note templates available: {len(DELAY_NOTES) + len(ROUTINE_NOTES):,}")
    print(f"Delay notes generated: {notes.isin(DELAY_NOTES).sum():,}")
    print(f"Routine notes generated: {notes.isin(ROUTINE_NOTES).sum():,}")
    print(f"Unavailable notes: {notes.eq(UNAVAILABLE_NOTE).sum():,}")

    # Compare the percentage of delay notes for short and long prep.
    duration = (
        prep_with_notes["food_ready_at"]
        - prep_with_notes["accepted_at"]
    ).dt.total_seconds() / 60

    valid = duration.notna()
    short = valid & duration.lt(LONG_PREP_MINUTES)
    long = valid & duration.ge(LONG_PREP_MINUTES)
    is_delay_note = notes.isin(DELAY_NOTES)

    print(f"\nShort-prep rows: {short.sum():,}")
    if short.any():
        print(f"Delay notes in short prep: {is_delay_note[short].mean() * 100:.2f}%")

    print(f"Long-prep rows: {long.sum():,}")
    if long.any():
        print(f"Delay notes in long prep: {is_delay_note[long].mean() * 100:.2f}%")

    print("\nThese notes are synthetic, not real restaurant messages.")
    print("Inspection only: no file was changed or saved.")


if __name__ == "__main__":
    main()