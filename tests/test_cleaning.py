"""Tests for the OrderPulse basic cleaning function."""

import pandas as pd

from orderpulse.data.cleaning import clean_orders


def sample_orders() -> pd.DataFrame:
    """Create a small dataset for testing."""
    return pd.DataFrame(
        {
            "Delivery_person_Age": [" 37 ", "NaN "],
            "Delivery_person_Ratings": ["4.9 ", " NaN"],
            "multiple_deliveries": ["0", "1"],
            "Time_taken(min)": ["(min) 24", "(min) 33"],
            "Order_Date": ["19-03-2022", "25-03-2022"],
            "City": [" Urban ", "NaN "],
        }
    )


def test_cleans_extra_spaces() -> None:
    """Text values should not retain surrounding spaces."""
    cleaned = clean_orders(sample_orders())

    assert cleaned.loc[0, "City"] == "Urban"


def test_identifies_missing_text() -> None:
    """Text written as NaN should become a missing value."""
    cleaned = clean_orders(sample_orders())

    assert pd.isna(cleaned.loc[1, "City"])
    assert pd.isna(cleaned.loc[1, "Delivery_person_Ratings"])


def test_converts_numeric_values() -> None:
    """Age, rating and delivery time should become numbers."""
    cleaned = clean_orders(sample_orders())

    assert cleaned.loc[0, "Delivery_person_Age"] == 37
    assert cleaned.loc[0, "Delivery_person_Ratings"] == 4.9
    assert cleaned.loc[0, "Time_taken(min)"] == 24


def test_converts_order_date() -> None:
    """An order date should be converted to a date value."""
    cleaned = clean_orders(sample_orders())

    assert cleaned.loc[0, "Order_Date"] == pd.Timestamp("2022-03-19")


def test_does_not_change_original_data() -> None:
    """Cleaning should leave the supplied raw DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    clean_orders(original)

    pd.testing.assert_frame_equal(original, before)


def test_cleans_weather_prefix_and_missing_marker() -> None:
    """Weather prefixes should be removed and NaN text treated as missing."""
    orders = sample_orders()
    orders["Weatherconditions"] = ["conditions Sunny", "conditions NaN "]

    cleaned = clean_orders(orders)

    assert cleaned.loc[0, "Weatherconditions"] == "Sunny"
    assert pd.isna(cleaned.loc[1, "Weatherconditions"])
