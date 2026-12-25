"""Tests for preliminary order-data validation."""

import pandas as pd
import pytest

from orderpulse.data.validation import validate_orders


def sample_orders() -> pd.DataFrame:
    """Create a small dataset with known quality issues."""
    return pd.DataFrame(
        {
            "ID": ["order-a", "order-b", "order-b", None],
            "Restaurant_latitude": [12.9, 12.9, 12.9, 0.0],
            "Restaurant_longitude": [77.6, 77.6, 77.6, 0.0],
            "Delivery_location_latitude": [13.0, 13.0, 13.0, 13.0],
            "Delivery_location_longitude": [77.7, 77.7, 77.7, 77.7],
            "order_placed_at": pd.to_datetime(
                [
                    "2022-03-21 10:00:00",
                    "2022-03-21 10:10:00",
                    None,
                    "2022-03-21 10:20:00",
                ]
            ).tz_localize("Asia/Kolkata"),
            "picked_up_at": pd.to_datetime(
                [
                    "2022-03-21 10:05:00",
                    "2022-03-21 10:05:00",
                    None,
                    "2022-03-21 10:25:00",
                ]
            ).tz_localize("Asia/Kolkata"),
            "sla_breach": [0, 1, None, 2],
        }
    )


def test_counts_missing_and_duplicate_ids() -> None:
    """Missing IDs and every row in a duplicate group should be counted."""
    result = validate_orders(sample_orders())

    assert result["missing_id_rows"] == 1
    assert result["duplicate_id_rows"] == 2


def test_counts_invalid_coordinates() -> None:
    """A row with zero restaurant coordinates should be flagged."""
    result = validate_orders(sample_orders())

    assert result["invalid_coordinate_rows"] == 1


def test_counts_timestamp_issues() -> None:
    """Missing placement times and reversed timestamps should be counted."""
    result = validate_orders(sample_orders())

    assert result["missing_order_timestamp_rows"] == 1
    assert result["pickup_before_order_rows"] == 1


def test_counts_invalid_sla_labels() -> None:
    """A non-missing label other than zero or one should be flagged."""
    result = validate_orders(sample_orders())

    assert result["invalid_sla_label_rows"] == 1


def test_reports_missing_columns() -> None:
    """A missing required column should produce a clear error."""
    orders = sample_orders().drop(columns=["ID"])

    with pytest.raises(ValueError, match="ID"):
        validate_orders(orders)


def test_does_not_change_original_data() -> None:
    """Validation should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    validate_orders(original)

    pd.testing.assert_frame_equal(original, before)
