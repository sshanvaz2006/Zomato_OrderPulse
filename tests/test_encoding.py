"""Tests for training-only category encoding."""

import pandas as pd
import pytest

from orderpulse.features.encoding import CategoryEncoder


def training_features() -> pd.DataFrame:
    """Create a small training sample."""
    return pd.DataFrame(
        {
            "restaurant_key": ["restaurant_b", "restaurant_a"],
            "zone_key": ["zone_2", "zone_1"],
        }
    )


def test_known_categories_receive_positive_indexes() -> None:
    """Categories seen during training should not use index zero."""
    encoder = CategoryEncoder().fit(training_features())

    encoded = encoder.transform(training_features())

    assert (encoded["restaurant_key_index"] > 0).all()
    assert (encoded["zone_key_index"] > 0).all()


def test_unknown_and_missing_categories_use_zero() -> None:
    """Unseen or missing validation categories should use index zero."""
    encoder = CategoryEncoder().fit(training_features())

    validation = pd.DataFrame(
        {
            "restaurant_key": ["new_restaurant", None],
            "zone_key": ["zone_1", "new_zone"],
        }
    )

    encoded = encoder.transform(validation)

    assert encoded.loc[0, "restaurant_key_index"] == 0
    assert encoded.loc[1, "restaurant_key_index"] == 0
    assert encoded.loc[0, "zone_key_index"] > 0
    assert encoded.loc[1, "zone_key_index"] == 0


def test_transform_requires_fit() -> None:
    """An unfitted encoder should report a clear error."""
    encoder = CategoryEncoder()

    with pytest.raises(RuntimeError, match="training data first"):
        encoder.transform(training_features())


def test_does_not_change_input_data() -> None:
    """Fitting and transforming should leave the input unchanged."""
    original = training_features()
    before = original.copy(deep=True)

    encoder = CategoryEncoder().fit(original)
    encoder.transform(original)

    pd.testing.assert_frame_equal(original, before)
