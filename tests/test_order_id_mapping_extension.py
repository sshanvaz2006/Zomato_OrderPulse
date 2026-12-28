"""Tests for source-date-only fictional mapping extensions."""

import pandas as pd
import pytest

from orderpulse.data.order_id_mapping import build_candidate_order_id_mapping
from orderpulse.data.order_id_mapping_extension import extend_candidate_mapping


def sample_orders() -> pd.DataFrame:
    """Return fictional orders with one date-only and one undated row."""
    return pd.DataFrame(
        {
            "ID": ["source-a", "source-b", "source-c"],
            "Order_Date": pd.to_datetime(
                ["2022-03-01", "2022-03-01", None]
            ),
            "order_placed_at": pd.to_datetime(
                ["2022-03-01T10:00:00Z", None, None],
                utc=True,
            ),
        }
    )


def test_preserves_existing_ids_and_marks_date_only_ids() -> None:
    orders = sample_orders()
    original_orders = orders.copy(deep=True)
    original_mapping = build_candidate_order_id_mapping(orders)
    mapping_copy = original_mapping.copy(deep=True)

    extended = extend_candidate_mapping(orders, original_mapping)

    pd.testing.assert_frame_equal(orders, original_orders)
    pd.testing.assert_frame_equal(original_mapping, mapping_copy)
    assert extended.loc[0, "candidate_order_id"] == original_mapping.loc[
        0, "candidate_order_id"
    ]
    assert extended.loc[1, "candidate_order_id"] == "ZMT-SIM-20220301-000002"
    assert extended.loc[1, "mapping_status"] == "MAPPED_SOURCE_DATE_ONLY"
    assert pd.isna(extended.loc[2, "candidate_order_id"])
    assert extended.loc[2, "mapping_status"] == "MISSING_PLACEMENT_TIME"


def test_extension_is_idempotent() -> None:
    orders = sample_orders()
    original = build_candidate_order_id_mapping(orders)

    first = extend_candidate_mapping(orders, original)
    second = extend_candidate_mapping(orders, first)

    pd.testing.assert_frame_equal(first, second)


def test_source_and_placement_date_disagreement_is_rejected() -> None:
    orders = sample_orders()
    mapping = build_candidate_order_id_mapping(orders)
    orders.loc[0, "Order_Date"] = pd.Timestamp("2022-03-02")

    with pytest.raises(ValueError, match="disagree"):
        extend_candidate_mapping(orders, mapping)


def test_mismatched_source_ids_are_rejected() -> None:
    orders = sample_orders()
    mapping = build_candidate_order_id_mapping(orders)
    mapping.loc[0, "source_order_id"] = "different-order"

    with pytest.raises(ValueError, match="matching unique"):
        extend_candidate_mapping(orders, mapping)
