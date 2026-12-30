"""Tests for the fictional API load-test helper."""

import pytest

from scripts.load_test_fictional_api import percentile


def test_nearest_rank_percentiles() -> None:
    values = [5.0, 1.0, 3.0, 2.0, 4.0]

    assert percentile(values, 0.50) == 3.0
    assert percentile(values, 0.95) == 5.0


def test_empty_values_are_rejected() -> None:
    with pytest.raises(ValueError):
        percentile([], 0.95)
