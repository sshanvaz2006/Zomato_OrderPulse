"""Tests for delay and SLA-breach labels."""

import pandas as pd

from orderpulse.data.labels import add_labels


def sample_orders() -> pd.DataFrame:
    """Create sample orders for label tests."""
    return pd.DataFrame(
        {
            "Time_taken(min)": [45, 40, 25, 30],
            "promised_eta_min": [30, 30, 30, None],
        }
    )


def test_delay_and_breach() -> None:
    """A 15-minute delay should be a breach."""
    result = add_labels(sample_orders())

    assert result.loc[0, "delay_min"] == 15
    assert result.loc[0, "sla_breach"] == 1


def test_ten_minutes_is_not_a_breach() -> None:
    """The rule is more than 10 minutes, not 10 or more."""
    result = add_labels(sample_orders())

    assert result.loc[1, "delay_min"] == 10
    assert result.loc[1, "sla_breach"] == 0


def test_early_delivery_and_missing_eta() -> None:
    """Early delivery is not a breach; missing ETA gives missing labels."""
    result = add_labels(sample_orders())

    assert result.loc[2, "delay_min"] == -5
    assert result.loc[2, "sla_breach"] == 0
    assert pd.isna(result.loc[3, "delay_min"])
    assert pd.isna(result.loc[3, "sla_breach"])


def test_does_not_change_original_data() -> None:
    """Creating labels should leave the input DataFrame unchanged."""
    original = sample_orders()
    before = original.copy(deep=True)

    add_labels(original)

    pd.testing.assert_frame_equal(original, before)
