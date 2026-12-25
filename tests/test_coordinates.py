"""Tests for coordinate cleaning."""

import pandas as pd

from orderpulse.data.coordinates import clean_coordinates


def sample_coordinates() -> pd.DataFrame:
    """Create sample rows with valid and invalid coordinates."""
    return pd.DataFrame(
        {
            "Restaurant_latitude": [12.9, -12.9, 0.0, 45.0],
            "Restaurant_longitude": [77.6, 77.6, 0.0, 77.6],
            "Delivery_location_latitude": [13.0, 13.0, 13.0, 13.0],
            "Delivery_location_longitude": [77.7, 77.7, 77.7, 77.7],
        }
    )


def test_keeps_valid_coordinates() -> None:
    """A valid order should remain in the returned data."""
    cleaned, summary = clean_coordinates(sample_coordinates())

    assert 0 in cleaned.index
    assert summary["valid_rows"] == 2


def test_repairs_negative_sign() -> None:
    """A negative sign should be fixed when the result is in the box."""
    cleaned, summary = clean_coordinates(sample_coordinates())

    assert cleaned.loc[1, "Restaurant_latitude"] == 12.9
    assert summary["sign_fixed_rows"] == 1


def test_excludes_invalid_coordinates() -> None:
    """Zero and out-of-box coordinates should be excluded."""
    cleaned, summary = clean_coordinates(sample_coordinates())

    assert 2 not in cleaned.index
    assert 3 not in cleaned.index
    assert summary["invalid_rows"] == 2


def test_does_not_change_original_data() -> None:
    """Coordinate cleaning should leave the input unchanged."""
    original = sample_coordinates()
    before = original.copy(deep=True)

    clean_coordinates(original)

    pd.testing.assert_frame_equal(original, before)
