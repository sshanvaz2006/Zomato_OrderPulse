"""Tests for the delivery-distance feature."""

import numpy as np
import pandas as pd

from orderpulse.features.distance import add_distance_feature


def sample_orders() -> pd.DataFrame:
    """Create two orders with known coordinates."""
    return pd.DataFrame(
        {
            "Restaurant_latitude": [0.0, 0.0],
            "Restaurant_longitude": [0.0, 0.0],
            "Delivery_location_latitude": [0.0, 0.0],
            "Delivery_location_longitude": [0.0, 1.0],
        }
    )


def test_adds_distance_column() -> None:
    """The returned data should include distance_km."""
    result = add_distance_feature(sample_orders())

    assert "distance_km" in result.columns
    assert len(result) == 2


def test_distance_values() -> None:
    """The calculated values should match known distances."""
    result = add_distance_feature(sample_orders())

    np.testing.assert_allclose(
        result["distance_km"],
        [0.0, 111.19],
        atol=0.1,
    )


def test_does_not_change_original_data() -> None:
    """Adding the feature should not modify the input data."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_distance_feature(original)

    pd.testing.assert_frame_equal(original, before)
