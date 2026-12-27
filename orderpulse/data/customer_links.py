"""Create preliminary fictional order-to-customer links."""

import numpy as np
import pandas as pd

from orderpulse.data.support_tickets import generate_support_tickets


def add_fictional_customers(
    orders: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign fictional customers before ticket generation.

    The same rows in the same order and seed produce the same assignments.
    Reordering rows can change assignments. These IDs are not real identities.
    """
    if "customer_id" in orders.columns:
        raise ValueError("Orders already contain customer_id")

    if "ID" not in orders.columns or not orders.columns.is_unique:
        raise ValueError("Orders need a unique ID column")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    ids = orders["ID"].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("Order IDs must be non-missing and unique")

    rng = np.random.default_rng(seed)
    numbers = pd.Series(
        rng.integers(1, 9001, size=len(orders)),
        dtype="string",
    ).str.zfill(8)

    result = orders.copy()
    result["customer_id"] = ("CUS-" + numbers).to_numpy()
    return result


def generate_linked_tickets(
    orders: pd.DataFrame,
    expected_count: int = 6000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate fictional tickets linked to existing fictional order customers."""
    if "customer_id" not in orders.columns:
        raise ValueError("Orders must contain customer_id")

    customers = orders["customer_id"].astype("string")
    if customers.isna().any() or not customers.str.fullmatch(r"CUS-\d{8}").all():
        raise ValueError("Invalid fictional customer IDs")

    ids = orders["ID"].astype("string")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Order IDs must be non-missing and unique")

    tickets = generate_support_tickets(
        orders,
        expected_count=expected_count,
        seed=seed,
    )

    customer_by_order = pd.Series(
        customers.to_numpy(),
        index=ids.to_numpy(),
    )
    linked = tickets["order_id"].astype("string").map(customer_by_order)

    if linked.isna().any():
        raise ValueError("A generated ticket could not be linked to its order")

    tickets["customer_id"] = linked.astype("string")
    return tickets
