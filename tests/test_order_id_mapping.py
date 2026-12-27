"""Tests for fictional candidate order-ID mapping."""

import pandas as pd
import pytest

from orderpulse.data.order_id_mapping import build_candidate_order_id_mapping


def sample_orders() -> pd.DataFrame:
    """Return fictional source orders, including one missing timestamp."""
    return pd.DataFrame(
        {
            "ID": ["source-b", "source-a", "source-c"],
            "order_placed_at": pd.to_datetime(
                ["2022-03-01T12:00:00Z", "2022-03-01T13:00:00Z", None],
                utc=True,
            ),
        }
    )


def test_mapping_preserves_input_and_leaves_missing_date_unmapped() -> None:
    orders = sample_orders()
    original = orders.copy(deep=True)

    mapping = build_candidate_order_id_mapping(orders)

    pd.testing.assert_frame_equal(orders, original)
    assert mapping["candidate_order_id"].notna().sum() == 2
    assert mapping.loc[2, "mapping_status"] == "MISSING_PLACEMENT_TIME"
    assert pd.isna(mapping.loc[2, "candidate_order_id"])
    assert mapping["candidate_order_id"].dropna().is_unique


def test_same_rows_give_same_mapping_after_reordering() -> None:
    orders = sample_orders()
    first = build_candidate_order_id_mapping(orders)
    second = build_candidate_order_id_mapping(
        orders.sample(frac=1, random_state=7)
    )

    pd.testing.assert_frame_equal(
        first.sort_values("source_order_id").reset_index(drop=True),
        second.sort_values("source_order_id").reset_index(drop=True),
    )


def test_duplicate_source_ids_are_rejected() -> None:
    orders = sample_orders()
    orders.loc[1, "ID"] = orders.loc[0, "ID"]

    with pytest.raises(ValueError, match="unique"):
        build_candidate_order_id_mapping(orders)


def test_naive_timestamps_are_rejected() -> None:
    orders = sample_orders()
    orders["order_placed_at"] = orders["order_placed_at"].dt.tz_localize(None)

    with pytest.raises(TypeError, match="timezone-aware"):
        build_candidate_order_id_mapping(orders)
