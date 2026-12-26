"""Tests for preliminary model-weight checkpoints."""

from pathlib import Path

import pytest
import torch

from orderpulse.models.checkpoint import load_model_weights, save_model_weights
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet


def make_model() -> OrderPulseNet:
    return OrderPulseNet({name: 4 for name in CATEGORY_ORDER})


def test_save_and_load_weights(tmp_path: Path) -> None:
    torch.manual_seed(42)

    original = make_model()
    restored = make_model()
    checkpoint = tmp_path / "model.pt"

    save_model_weights(original, checkpoint)
    load_model_weights(restored, checkpoint)

    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name])

    assert restored.training is False


def test_save_does_not_overwrite(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    model = make_model()

    save_model_weights(model, checkpoint)

    with pytest.raises(FileExistsError):
        save_model_weights(model, checkpoint)


def test_rejects_non_dictionary_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "invalid.pt"
    torch.save(torch.tensor([1.0]), checkpoint)

    with pytest.raises(TypeError, match="weights dictionary"):
        load_model_weights(make_model(), checkpoint)
