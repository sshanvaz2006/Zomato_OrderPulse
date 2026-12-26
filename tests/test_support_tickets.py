"""Tests for the fictional support-ticket generator."""

import numpy as np
import pandas as pd
import pytest

from orderpulse.data.support_tickets import (
    _ticket_probabilities,
    generate_support_tickets,
)


def make_orders(count: int = 1000) -> pd.DataFrame:
    """Return fictional order rows."""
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
            "Weatherconditions": np.where(
                np.arange(count) % 3 == 0,
                "conditions Stormy",
                "conditions Sunny",
            ),
        }
    )


def test_reproducible_and_does_not_modify_orders() -> None:
    orders = make_orders()
    original = orders.copy(deep=True)

    first = generate_support_tickets(orders, expected_count=100, seed=42)
    second = generate_support_tickets(orders, expected_count=100, seed=42)

    assert len(first) > 0
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(orders, original)


def test_ticket_ids_and_source_order_links() -> None:
    orders = make_orders()
    tickets = generate_support_tickets(orders, expected_count=100)

    assert tickets["ticket_id"].is_unique
    assert tickets["ticket_id"].str.fullmatch(r"TKT-\d{8}").all()
    assert tickets["order_id"].is_unique
    assert tickets["order_id"].isin(orders["ID"]).all()
    assert tickets["customer_id"].str.fullmatch(r"CUS-\d{8}").all()
    assert (tickets["credit_inr"] == 0).all()


def test_ticket_times_are_after_promised_eta() -> None:
    orders = make_orders()
    tickets = generate_support_tickets(orders, expected_count=100)

    joined = tickets.merge(
        orders[["ID", "order_placed_at", "promised_eta_min"]],
        left_on="order_id",
        right_on="ID",
        validate="one_to_one",
    )

    extra = (
        joined["created_at"]
        - joined["order_placed_at"]
        - pd.to_timedelta(joined["promised_eta_min"], unit="min")
    )

    assert extra.between(
        pd.Timedelta(minutes=5),
        pd.Timedelta(minutes=45),
    ).all()


def test_probabilities_increase_with_delay_and_storm() -> None:
    delay = np.array([12.0, 12.0, 22.0], dtype=np.float64)
    multipliers = np.array([1.0, 1.6, 1.0], dtype=np.float64)

    probabilities = _ticket_probabilities(delay, multipliers, expected_count=1)

    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(probabilities[0] * 1.6)
    assert probabilities[2] > probabilities[0]


def test_rejects_naive_timestamps() -> None:
    orders = make_orders()
    orders["order_placed_at"] = orders["order_placed_at"].dt.tz_localize(None)

    with pytest.raises(TypeError, match="timezone-aware"):
        generate_support_tickets(orders, expected_count=100)


def test_rejects_duplicate_source_ids() -> None:
    orders = make_orders()
    orders.loc[1, "ID"] = orders.loc[0, "ID"]

    with pytest.raises(ValueError, match="unique"):
        generate_support_tickets(orders, expected_count=100)


def test_rejects_missing_required_column() -> None:
    orders = make_orders().drop(columns=["Weatherconditions"])

    with pytest.raises(ValueError, match="Missing required"):
        generate_support_tickets(orders, expected_count=100)
