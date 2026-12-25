"""Additional leakage tests for rolling restaurant counts."""

import pandas as pd

from orderpulse.features.rolling import add_kitchen_load


def sample_orders() -> pd.DataFrame:
    """Create three orders for the same restaurant."""
    return pd.DataFrame(
        {
            "order_id": ["first", "second", "third"],
            "restaurant_key": ["A", "A", "A"],
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-21 10:00:00",
                    "2022-03-21 10:10:00",
                    "2022-03-21 10:20:00",
                ]
            ).tz_localize("Asia/Kolkata"),
        }
    )


def counts_by_order(orders: pd.DataFrame) -> pd.Series:
    """Return rolling counts indexed by order ID."""
    result = add_kitchen_load(orders)

    return result.set_index("order_id")["kitchen_load_30m"].sort_index()


def test_future_order_does_not_change_past_counts() -> None:
    """Adding a later order must not change earlier counts."""
    orders = sample_orders()

    before = counts_by_order(orders.iloc[:2])
    after = counts_by_order(orders)

    pd.testing.assert_series_equal(
        before,
        after.loc[before.index],
    )


def test_row_order_does_not_change_counts() -> None:
    """Shuffling input rows should not change counts for each order."""
    orders = sample_orders()

    original_counts = counts_by_order(orders)
    shuffled_counts = counts_by_order(orders.sample(frac=1, random_state=42))

    pd.testing.assert_series_equal(original_counts, shuffled_counts)
