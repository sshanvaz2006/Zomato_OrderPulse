"""Tests for fictional candidate table links."""

import pandas as pd
import pytest

from orderpulse.data.candidate_links import link_candidate_tables
from orderpulse.data.order_id_mapping import build_candidate_order_id_mapping
from orderpulse.data.order_id_mapping_extension import extend_candidate_mapping


def tables() -> tuple[pd.DataFrame, ...]:
    """Return small fictional inputs with one missing placement time."""
    orders = pd.DataFrame(
        {
            "ID": ["source-a", "source-b"],
            "Order_Date": pd.to_datetime(["2022-03-01", "2022-03-01"]),
            "order_placed_at": pd.to_datetime(
                ["2022-03-01T10:00:00Z", None],
                utc=True,
            ),
            "customer_id": ["CUS-00000001", "CUS-00000002"],
        }
    )
    prep = pd.DataFrame({"source_order_id": ["source-a", "source-b"]})
    pings = pd.DataFrame({"order_id": ["source-a", "source-a"]})
    tickets = pd.DataFrame(
        {
            "ticket_id": ["TKT-00000001"],
            "order_id": ["source-b"],
            "customer_id": ["CUS-00000002"],
        }
    )
    mapping = extend_candidate_mapping(
        orders,
        build_candidate_order_id_mapping(orders),
    )
    return orders, prep, pings, tickets, mapping


def test_links_tables_without_modifying_inputs() -> None:
    inputs = tables()
    originals = [frame.copy(deep=True) for frame in inputs]

    linked = link_candidate_tables(*inputs)

    for original, current in zip(originals, inputs, strict=True):
        pd.testing.assert_frame_equal(original, current)

    assert linked["orders"]["order_id"].is_unique
    assert linked["orders"]["order_id"].notna().all()
    assert linked["prep_logs"]["order_id"].notna().all()
    assert linked["rider_pings"]["order_id"].notna().all()
    assert linked["support_tickets"]["order_id"].notna().all()
    assert linked["orders"]["order_placed_at"].isna().sum() == 1
    assert linked["support_tickets"].loc[0, "source_order_id"] == "source-b"


def test_unknown_ping_order_is_rejected() -> None:
    orders, prep, pings, tickets, mapping = tables()
    pings.loc[0, "order_id"] = "unknown"

    with pytest.raises(ValueError, match="unknown order"):
        link_candidate_tables(orders, prep, pings, tickets, mapping)


def test_ticket_customer_mismatch_is_rejected() -> None:
    orders, prep, pings, tickets, mapping = tables()
    tickets.loc[0, "customer_id"] = "CUS-99999999"

    with pytest.raises(ValueError, match="customer"):
        link_candidate_tables(orders, prep, pings, tickets, mapping)


def test_mapping_date_mismatch_is_rejected() -> None:
    orders, prep, pings, tickets, mapping = tables()
    mapping.loc[0, "candidate_order_id"] = "ZMT-SIM-20220302-000001"

    with pytest.raises(ValueError, match="source date"):
        link_candidate_tables(orders, prep, pings, tickets, mapping)


def test_missing_prep_row_is_rejected() -> None:
    orders, prep, pings, tickets, mapping = tables()
    prep = prep.iloc[:1].copy()

    with pytest.raises(ValueError, match="one row per"):
        link_candidate_tables(orders, prep, pings, tickets, mapping)
