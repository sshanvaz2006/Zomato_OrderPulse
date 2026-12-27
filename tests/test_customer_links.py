"""Tests for preliminary fictional order-to-customer links."""

import numpy as np
import pandas as pd
import pytest

from orderpulse.data.customer_links import (
    add_fictional_customers,
    generate_linked_tickets,
)


def make_orders() -> pd.DataFrame:
    """Build small fictional order input."""
    count = 1000
    return pd.DataFrame(
        {
            "ID": [f"source-{index:04d}" for index in range(count)],
            "order_placed_at": pd.date_range(
                "2022-03-01",
                periods=count,
                freq="min",
                tz="Asia/Kolkata",
            ),
            "promised_eta_min": np.full(count, 30),
            "delay_min": np.linspace(-20, 30, count),
            "Weatherconditions": np.full(count, "conditions Sunny"),
        }
    )


def test_customers_are_reproducible_and_input_is_unchanged() -> None:
    orders = make_orders()
    original = orders.copy(deep=True)

    first = add_fictional_customers(orders)
    second = add_fictional_customers(orders)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(orders, original)
    assert first["customer_id"].str.fullmatch(r"CUS-\d{8}").all()


def test_tickets_match_their_order_customer() -> None:
    orders = add_fictional_customers(make_orders())
    tickets = generate_linked_tickets(orders, expected_count=100)

    joined = tickets.merge(
        orders[["ID", "customer_id"]],
        left_on="order_id",
        right_on="ID",
        validate="one_to_one",
        suffixes=("_ticket", "_order"),
    )

    assert len(joined) == len(tickets)
    assert (joined["customer_id_ticket"] == joined["customer_id_order"]).all()


def test_existing_customer_column_is_not_overwritten() -> None:
    orders = add_fictional_customers(make_orders())

    with pytest.raises(ValueError, match="already contain"):
        add_fictional_customers(orders)


def test_duplicate_order_ids_are_rejected() -> None:
    orders = make_orders()
    orders.loc[1, "ID"] = orders.loc[0, "ID"]

    with pytest.raises(ValueError, match="unique"):
        add_fictional_customers(orders)


def test_invalid_customer_id_is_rejected() -> None:
    orders = add_fictional_customers(make_orders())
    orders.loc[0, "customer_id"] = "not-a-customer"

    with pytest.raises(ValueError, match="Invalid fictional"):
        generate_linked_tickets(orders, expected_count=100)
