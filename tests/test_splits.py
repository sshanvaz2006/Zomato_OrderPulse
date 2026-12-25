"""Tests for the OrderPulse time-based split."""

import pandas as pd
import pytest

from orderpulse.data.splits import split_by_date


def sample_orders() -> pd.DataFrame:
    """Create orders across ten dates plus one missing timestamp."""
    timestamps = list(
        pd.date_range(
            start="2022-03-01",
            periods=10,
            freq="D",
            tz="Asia/Kolkata",
        )
    )
    timestamps.append(pd.NaT)

    return pd.DataFrame(
        {
            "order_id": [f"order-{number}" for number in range(11)],
            "order_placed_at": timestamps,
        }
    )


def test_splits_in_chronological_order() -> None:
    """Training dates should come before validation and test dates."""
    train, validation, test, _ = split_by_date(sample_orders())

    assert train["order_placed_at"].max() < validation["order_placed_at"].min()
    assert validation["order_placed_at"].max() < test["order_placed_at"].min()


def test_missing_timestamp_is_excluded() -> None:
    """An order without a timestamp should be returned separately."""
    train, validation, test, excluded = split_by_date(sample_orders())

    assert len(excluded) == 1
    assert excluded["order_placed_at"].isna().all()
    assert train["order_placed_at"].notna().all()
    assert validation["order_placed_at"].notna().all()
    assert test["order_placed_at"].notna().all()


def test_all_rows_are_accounted_for() -> None:
    """No order should be silently lost or duplicated."""
    orders = sample_orders()
    train, validation, test, excluded = split_by_date(orders)

    combined = pd.concat([train, validation, test, excluded])

    assert len(combined) == len(orders)
    assert set(combined["order_id"]) == set(orders["order_id"])


def test_requires_at_least_three_dates() -> None:
    """A split cannot be made from fewer than three valid dates."""
    orders = sample_orders().iloc[:2].copy()

    with pytest.raises(ValueError, match="At least three unique dates"):
        split_by_date(orders)


def test_does_not_change_original_data() -> None:
    """Splitting should not modify the input DataFrame."""
    original = sample_orders()
    before = original.copy(deep=True)

    split_by_date(original)

    pd.testing.assert_frame_equal(original, before)
