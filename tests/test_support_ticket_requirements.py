"""Tests for specific support-ticket PRD requirements."""

import numpy as np
import pytest

from orderpulse.data.support_tickets import _ticket_probabilities


def test_delay_curve_is_centred_at_twelve_minutes() -> None:
    """Equal offsets around 12 have symmetric probabilities."""
    delays = np.array([2.0, 12.0, 22.0], dtype=np.float64)
    multipliers = np.ones(3, dtype=np.float64)

    probabilities = _ticket_probabilities(
        delays,
        multipliers,
        expected_count=1,
    )

    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(
        (probabilities[0] + probabilities[2]) / 2
    )
