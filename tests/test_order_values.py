"""Tests for fictional order-value generation."""

import pandas as pd
import pytest

from orderpulse.data.order_values import add_fictional_order_values


def sample_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return small fictional inputs."""
    orders = pd.DataFrame({"restaurant_key": ["R1", "R2", "R1"]})
    restaurants = pd.DataFrame(
        {
            "restaurant_key": ["R1", "R2"],
            "cuisine_primary": ["Biryani", "Pizza"],
        }
    )
    return orders, restaurants


def test_values_are_reproducible_and_inputs_unchanged() -> None:
    orders, restaurants = sample_tables()
    original_orders = orders.copy(deep=True)
    original_restaurants = restaurants.copy(deep=True)

    first = add_fictional_order_values(orders, restaurants)
    second = add_fictional_order_values(orders, restaurants)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(orders, original_orders)
    pd.testing.assert_frame_equal(restaurants, original_restaurants)
    assert first["order_value_inr"].between(1.0, 4500.0).all()


def test_unknown_restaurant_is_rejected() -> None:
    orders, restaurants = sample_tables()
    orders.loc[0, "restaurant_key"] = "UNKNOWN"

    with pytest.raises(ValueError, match="known fictional cuisine"):
        add_fictional_order_values(orders, restaurants)


def test_duplicate_restaurant_keys_are_rejected() -> None:
    orders, restaurants = sample_tables()
    restaurants.loc[1, "restaurant_key"] = "R1"

    with pytest.raises(ValueError, match="unique"):
        add_fictional_order_values(orders, restaurants)


def test_existing_values_are_not_overwritten() -> None:
    orders, restaurants = sample_tables()
    orders["order_value_inr"] = 100.0

    with pytest.raises(ValueError, match="already contain"):
        add_fictional_order_values(orders, restaurants)
