"""Generate preliminary synthetic supporting data for OrderPulse."""

import numpy as np
import pandas as pd


def generate_prep_logs(
    orders: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate preliminary synthetic prep timestamps.

    The same input rows in the same order and the same seed produce
    the same output. These timestamps are synthetic, not real records.
    """
    records = orders.reset_index(drop=True).copy()

    required_columns = ["ID", "order_placed_at", "picked_up_at"]
    missing_columns = [column for column in required_columns if column not in records.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    rng = np.random.default_rng(seed)
    row_count = len(records)

    placed = records["order_placed_at"]
    pickup = records["picked_up_at"]

    valid_times = placed.notna() & pickup.notna() & pickup.ge(placed)

    # Simulate acceptance 0.5–3 minutes after order placement.
    acceptance_offset = pd.to_timedelta(
        rng.uniform(0.5, 3.0, size=row_count),
        unit="min",
    )

    accepted = placed + acceptance_offset

    # Keep the simulated acceptance no later than pickup.
    accepted = accepted.where(accepted.le(pickup), pickup)
    accepted = accepted.where(valid_times)

    # Simulate food being ready 1–6 minutes before pickup.
    ready_offset = pd.to_timedelta(
        rng.uniform(1.0, 6.0, size=row_count),
        unit="min",
    )

    ready = pickup - ready_offset

    # Keep the synthetic event order consistent.
    ready = ready.where(ready.ge(accepted), accepted)
    ready = ready.where(valid_times)

    # Simulate roughly 3% missing food-ready timestamps.
    simulated_missing = rng.random(row_count) < 0.03
    ready = ready.mask(simulated_missing)

    return pd.DataFrame(
        {
            "source_order_id": records["ID"],
            "accepted_at": accepted,
            "food_ready_at": ready,
        }
    )
