"""Tests for temporary restaurant grouping keys."""

import pandas as pd

from orderpulse.data.restaurant_keys import add_restaurant_key


def sample_orders() -> pd.DataFrame:
    """Create orders with repeated and missing coordinates."""
    return pd.DataFrame(
        {
            "Restaurant_latitude": [12.9, 12.9, 13.0, None],
            "Restaurant_longitude": [77.6, 77.6, 77.7, 77.6],
        }
    )


def test_same_coordinates_have_same_key() -> None:
    """Orders at the same coordinates should share a grouping key."""
    result = add_restaurant_key(sample_orders())

    assert result.loc[0, "restaurant_key"] == result.loc[1, "restaurant_key"]


def test_different_coordinates_have_different_keys() -> None:
    """Different coordinate pairs should produce different keys."""
    result = add_restaurant_key(sample_orders())

    assert result.loc[0, "restaurant_key"] != result.loc[2, "restaurant_key"]


def test_missing_coordinate_has_missing_key() -> None:
    """A missing coordinate should not produce a restaurant key."""
    result = add_restaurant_key(sample_orders())

    assert pd.isna(result.loc[3, "restaurant_key"])


def test_does_not_change_original_data() -> None:
    """Creating keys should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_restaurant_key(original)

    pd.testing.assert_frame_equal(original, before)
