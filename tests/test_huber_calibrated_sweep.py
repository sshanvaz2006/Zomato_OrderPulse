"""Tests for the expanded preliminary Huber sweep configuration."""

from scripts.huber_calibrated_sweep_preliminary import EXPERIMENTS


def test_huber_mse_and_extra_configuration_are_present() -> None:
    assert len(EXPERIMENTS) == 6
    assert [delta for _, _, _, delta in EXPERIMENTS] == [
        2.0,
        5.0,
        8.0,
        12.0,
        None,
        12.0,
    ]

    for _, multiplier, classification_weight, _ in EXPERIMENTS[:5]:
        assert multiplier == 1.0
        assert classification_weight == 5.0

    assert EXPERIMENTS[5][1:] == (0.5, 1.0, 12.0)
