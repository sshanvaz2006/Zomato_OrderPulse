"""Tests for hypothetical neural context preparation."""

import pandas as pd
import pytest
import torch

from orderpulse.models.network import CATEGORY_ORDER
from orderpulse.models.preprocessing_transform import PreparedInputs
from scripts.compare_neural_context import (
    CONTEXT_COLUMNS,
    add_hypothetical_context,
    fit_context_mappings,
)


def fake_inputs(count: int) -> PreparedInputs:
    """Return empty fictional model inputs."""
    return PreparedInputs(
        dense=torch.zeros((count, 32), dtype=torch.float32),
        categories={name: torch.zeros(count, dtype=torch.long) for name in CATEGORY_ORDER},
        text_embedding=torch.zeros((count, 384), dtype=torch.float32),
        text_available=torch.zeros(count, dtype=torch.bool),
    )


def training_context() -> pd.DataFrame:
    """Return two fictional training rows."""
    return pd.DataFrame(
        {
            "City": ["Metro", "Urban"],
            "Weatherconditions": ["Sunny", "Stormy"],
            "Road_traffic_density": ["Low", "High"],
            "Festival": ["No", "Yes"],
        }
    )


def test_training_only_mappings_and_unknown_values() -> None:
    train = training_context()
    original = train.copy(deep=True)
    mappings = fit_context_mappings(train)

    later = train.copy()
    later.loc[0, "City"] = "Unseen city"
    later.loc[0, "Festival"] = "Unseen festival"
    inputs = fake_inputs(len(later))

    result = add_hypothetical_context(later, inputs, mappings, numeric_width=8)

    pd.testing.assert_frame_equal(train, original)
    assert int(result.categories["city"][0]) == 0
    assert int(result.categories["city"][1]) > 0
    assert torch.count_nonzero(result.dense[0, 8:10]).item() == 0
    assert torch.count_nonzero(result.dense[1, 8:10]).item() == 1
    assert torch.count_nonzero(inputs.dense).item() == 0


def test_missing_context_column_is_rejected() -> None:
    train = training_context().drop(columns=["Festival"])

    with pytest.raises(ValueError, match="Missing context"):
        fit_context_mappings(train)


def test_too_many_festival_categories_are_rejected() -> None:
    train = pd.DataFrame(
        {
            name: [f"value-{index}" for index in range(25)]
            for name in CONTEXT_COLUMNS
        }
    )
    mappings = fit_context_mappings(train)

    with pytest.raises(ValueError, match="dense slots"):
        add_hypothetical_context(train, fake_inputs(len(train)), mappings, 8)
