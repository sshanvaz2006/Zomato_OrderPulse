"""Create delay and SLA-breach labels for OrderPulse."""

import pandas as pd


def add_labels(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with delay and SLA-breach labels."""
    result = orders.copy()

    actual = pd.to_numeric(result["Time_taken(min)"], errors="coerce")
    promised = pd.to_numeric(result["promised_eta_min"], errors="coerce")

    # Negative delay means the delivery was early.
    result["delay_min"] = actual - promised

    # A breach is a delay strictly greater than 10 minutes.
    breach = result["delay_min"].gt(10)

    # If delay is missing, the breach label must also remain missing.
    result["sla_breach"] = breach.where(result["delay_min"].notna()).astype("Int8")

    return result
