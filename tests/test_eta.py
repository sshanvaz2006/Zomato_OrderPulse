"""Tests for the simulated promised ETA."""

import pandas as pd

from orderpulse.features.eta import add_promised_eta


def sample_orders() -> pd.DataFrame:
    """Create sample orders with different city types."""
    return pd.DataFrame(
        {
            "City": [
                "Metropolitian",
                "Urban",
                "Semi-Urban",
                "NaN",
            ],
            "distance_km": [5.0, 5.0, 5.0, 5.0],
        }
    )


def test_calculates_eta_for_each_city_type() -> None:
    """The city base should affect the simulated ETA."""
    result = add_promised_eta(sample_orders())

    assert result.loc[0, "promised_eta_min"] == 31
    assert result.loc[1, "promised_eta_min"] == 33
    assert result.loc[2, "promised_eta_min"] == 37


def test_missing_city_produces_missing_eta() -> None:
    """An unknown city should not receive a guessed ETA."""
    result = add_promised_eta(sample_orders())

    assert pd.isna(result.loc[3, "promised_eta_min"])


def test_eta_is_limited_to_prd_range() -> None:
    """The ETA should stay between 20 and 55 minutes."""
    orders = pd.DataFrame(
        {
            "City": ["Urban", "Urban"],
            "distance_km": [0.0, 100.0],
        }
    )

    result = add_promised_eta(orders)

    assert result.loc[0, "promised_eta_min"] == 20
    assert result.loc[1, "promised_eta_min"] == 55


def test_does_not_change_original_data() -> None:
    """Adding the ETA should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_promised_eta(original)

    pd.testing.assert_frame_equal(original, before)
