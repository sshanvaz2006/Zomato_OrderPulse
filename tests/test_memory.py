"""Tests for basic DataFrame memory optimisation."""

import pandas as pd

from orderpulse.data.memory import memory_bytes, optimise_memory


def sample_orders() -> pd.DataFrame:
    """Create data with repeated text and integer values."""
    return pd.DataFrame(
        {
            "city_type": pd.Series(
                ["Urban", "Urban", "Urban", "Urban"],
                dtype="string",
            ),
            "count": pd.Series([1, 2, 3, 4], dtype="int64"),
        }
    )


def test_repeated_text_becomes_category() -> None:
    """Repeated text should use the category data type."""
    result = optimise_memory(sample_orders())

    assert isinstance(result["city_type"].dtype, pd.CategoricalDtype)


def test_values_are_preserved() -> None:
    """Optimisation should preserve the original values."""
    original = sample_orders()
    result = optimise_memory(original)

    pd.testing.assert_series_equal(
        result["city_type"].astype("string"),
        original["city_type"],
    )

    assert result["count"].tolist() == original["count"].tolist()


def test_does_not_change_original_data() -> None:
    """Optimisation should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    optimise_memory(original)

    pd.testing.assert_frame_equal(original, before)


def test_memory_measurement_is_positive() -> None:
    """A non-empty sample should have measurable memory usage."""
    assert memory_bytes(sample_orders()) > 0
