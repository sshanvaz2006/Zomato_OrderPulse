"""Tests for local-model sample selection."""

import pytest

from scripts.evaluate_ollama_tool_sample import select_sample


def test_selects_evenly_spaced_inputs():
    cases = [{"id": str(index)} for index in range(6)]

    selected = select_sample(cases, 3)

    assert [case["id"] for case in selected] == ["0", "2", "5"]


def test_rejects_invalid_sample_size():
    with pytest.raises(ValueError):
        select_sample([{"id": "one"}], 2)
