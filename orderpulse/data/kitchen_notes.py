"""Generate synthetic kitchen notes for preliminary prep logs."""

import numpy as np
import pandas as pd

# Ten situations multiplied by three endings = 30 delay-note templates.
DELAY_REASONS = [
    "Bulk order ahead",
    "Large party order in progress",
    "Oven queue is longer than usual",
    "Gas refill is taking time",
    "Fresh batch preparation is delayed",
    "Kitchen staff are handling a rush",
    "Packaging material needs replenishing",
    "Multiple orders arrived together",
    "Extra preparation is needed",
    "Cooking station is occupied",
]

DELAY_ENDINGS = [
    "preparation may take longer",
    "the kitchen is working through the queue",
    "please allow extra preparation time",
]

# Ten situations multiplied by three endings = 30 routine-note templates.
ROUTINE_REASONS = [
    "Ingredients are ready",
    "Kitchen station is available",
    "Order is in the normal preparation queue",
    "Packing materials are ready",
    "Cooking has started",
    "The kitchen has accepted the order",
    "Preparation is proceeding normally",
    "The order is being assembled",
    "Staff are preparing the items",
    "The kitchen is following the usual workflow",
]

ROUTINE_ENDINGS = [
    "no unusual issue reported",
    "preparation is proceeding as planned",
    "the team is working on the order",
]

DELAY_NOTES = [f"{reason}; {ending}" for reason in DELAY_REASONS for ending in DELAY_ENDINGS]

ROUTINE_NOTES = [f"{reason}; {ending}" for reason in ROUTINE_REASONS for ending in ROUTINE_ENDINGS]

UNAVAILABLE_NOTE = "Preparation status unavailable"

# Initial simulation assumption: 8 minutes or more counts as long.
LONG_PREP_MINUTES = 8.0


def add_synthetic_kitchen_notes(
    prep_logs: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a copy with one synthetic note per prep-log row.

    Notes are more likely to mention delay when the simulated elapsed
    preparation time is long. They are not real restaurant messages.
    """
    result = prep_logs.copy()

    required_columns = ["accepted_at", "food_ready_at"]
    missing_columns = [column for column in required_columns if column not in result.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Use a separate reproducible random stream for note generation.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    row_count = len(result)

    accepted = result["accepted_at"]
    ready = result["food_ready_at"]

    available = accepted.notna() & ready.notna() & ready.ge(accepted)

    prep_minutes = (ready - accepted).dt.total_seconds() / 60
    long_prep = prep_minutes.ge(LONG_PREP_MINUTES).fillna(False)

    # Simulation assumption: delay notes are more likely for long prep.
    delay_probability = np.where(long_prep.to_numpy(), 0.8, 0.2)
    choose_delay = rng.random(row_count) < delay_probability

    delay_choices = rng.choice(DELAY_NOTES, size=row_count)
    routine_choices = rng.choice(ROUTINE_NOTES, size=row_count)

    selected_notes = np.where(
        choose_delay,
        delay_choices,
        routine_choices,
    )

    result["kitchen_note"] = np.where(
        available.to_numpy(),
        selected_notes,
        UNAVAILABLE_NOTE,
    )

    return result
