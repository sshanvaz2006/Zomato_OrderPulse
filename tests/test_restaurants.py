"""Tests for preliminary synthetic restaurant generation."""

import pandas as pd

from orderpulse.data.restaurants import generate_restaurants


def sample_orders() -> pd.DataFrame:
    """Create orders with repeated and missing restaurant keys."""
    return pd.DataFrame(
        {
            "restaurant_key": [
                "restaurant_b",
                "restaurant_a",
                "restaurant_b",
                None,
            ]
        }
    )


def test_one_row_per_valid_restaurant() -> None:
    """Repeated keys should produce only one restaurant row."""
    result = generate_restaurants(sample_orders())

    assert len(result) == 2
    assert result["restaurant_key"].is_unique


def test_missing_key_is_excluded() -> None:
    """A missing restaurant key should not create a restaurant."""
    result = generate_restaurants(sample_orders())

    assert result["restaurant_key"].notna().all()


def test_generated_attributes_are_in_expected_ranges() -> None:
    """Synthetic capacity, rating and prep values should be valid."""
    result = generate_restaurants(sample_orders())

    assert result["kitchen_capacity"].between(2, 12).all()
    assert result["rating"].between(3.0, 5.0).all()
    assert result["simulated_prep_baseline_min"].between(8.0, 30.0).all()


def test_generation_is_reproducible() -> None:
    """The same restaurant keys and seed should give the same table."""
    orders = sample_orders()

    first = generate_restaurants(orders, seed=42)
    second = generate_restaurants(orders, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_does_not_change_original_data() -> None:
    """Restaurant generation should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    generate_restaurants(original)

    pd.testing.assert_frame_equal(original, before)
