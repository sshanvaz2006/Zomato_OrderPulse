"""Tests for preliminary geographical zone keys."""

import pandas as pd

from orderpulse.data.zones import add_zone_key


def sample_orders() -> pd.DataFrame:
    """Create coordinates inside and outside the grid."""
    return pd.DataFrame(
        {
            "Restaurant_latitude": [12.91, 12.92, 13.11, 0.0, None],
            "Restaurant_longitude": [77.61, 77.62, 77.81, 0.0, 77.6],
        }
    )


def test_nearby_points_share_a_grid_cell() -> None:
    """Points in the same cell should have the same key."""
    result = add_zone_key(sample_orders())

    assert result.loc[0, "zone_key"] == result.loc[1, "zone_key"]


def test_different_cells_have_different_keys() -> None:
    """Points in different cells should have different keys."""
    result = add_zone_key(sample_orders())

    assert result.loc[0, "zone_key"] != result.loc[2, "zone_key"]


def test_invalid_and_missing_coordinates_have_no_key() -> None:
    """Coordinates outside the grid or missing should remain unassigned."""
    result = add_zone_key(sample_orders())

    assert pd.isna(result.loc[3, "zone_key"])
    assert pd.isna(result.loc[4, "zone_key"])


def test_does_not_change_original_data() -> None:
    """Creating zones should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_zone_key(original)

    pd.testing.assert_frame_equal(original, before)
