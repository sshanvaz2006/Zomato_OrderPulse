"""Tests for synthetic kitchen-note generation."""

import pandas as pd

from orderpulse.data.kitchen_notes import (
    DELAY_NOTES,
    ROUTINE_NOTES,
    UNAVAILABLE_NOTE,
    add_synthetic_kitchen_notes,
)


def sample_prep_logs() -> pd.DataFrame:
    """Create sample synthetic prep timestamps."""
    return pd.DataFrame(
        {
            "accepted_at": pd.to_datetime(
                [
                    "2022-03-21 10:00:00",
                    "2022-03-21 10:00:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
            "food_ready_at": pd.to_datetime(
                [
                    "2022-03-21 10:03:00",
                    "2022-03-21 10:12:00",
                    None,
                ]
            ).tz_localize("Asia/Kolkata"),
        }
    )


def test_note_library_contains_sixty_unique_templates() -> None:
    """The generated template library should contain 60 unique notes."""
    notes = DELAY_NOTES + ROUTINE_NOTES

    assert len(notes) == 60
    assert len(set(notes)) == 60


def test_generation_is_reproducible() -> None:
    """The same inputs and seed should produce the same notes."""
    prep = sample_prep_logs()

    first = add_synthetic_kitchen_notes(prep, seed=42)
    second = add_synthetic_kitchen_notes(prep, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_missing_times_receive_unavailable_note() -> None:
    """Missing preparation times should not create a guessed status."""
    result = add_synthetic_kitchen_notes(sample_prep_logs())

    assert result.loc[2, "kitchen_note"] == UNAVAILABLE_NOTE


def test_long_prep_has_more_delay_notes() -> None:
    """In a large sample, long prep should have more delay notes."""
    start = pd.Timestamp("2022-03-21 10:00:00", tz="Asia/Kolkata")

    prep = pd.DataFrame(
        {
            "accepted_at": [start] * 2000,
            "food_ready_at": (
                [start + pd.Timedelta(minutes=3)] * 1000 + [start + pd.Timedelta(minutes=12)] * 1000
            ),
        }
    )

    result = add_synthetic_kitchen_notes(prep, seed=42)

    short_delay_count = result.iloc[:1000]["kitchen_note"].isin(DELAY_NOTES).sum()

    long_delay_count = result.iloc[1000:]["kitchen_note"].isin(DELAY_NOTES).sum()

    assert long_delay_count > short_delay_count


def test_does_not_change_original_data() -> None:
    """Generating notes should leave the input DataFrame unchanged."""
    original = sample_prep_logs()
    before = original.copy(deep=True)

    add_synthetic_kitchen_notes(original)

    pd.testing.assert_frame_equal(original, before)
