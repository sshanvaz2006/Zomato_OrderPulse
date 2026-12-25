"""Tests for the preliminary OrderPulseNet architecture."""

import pytest
import torch

from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet


def vocab_sizes() -> dict[str, int]:
    """Return small fictional vocabularies, including unknown index zero."""
    return {name: 4 for name in CATEGORY_ORDER}


def categories(batch_size: int) -> dict[str, torch.Tensor]:
    """Return fictional category indices."""
    return {
        name: torch.ones(batch_size, dtype=torch.long)
        for name in CATEGORY_ORDER
    }


def test_returns_two_outputs_for_each_order() -> None:
    model = OrderPulseNet(vocab_sizes())

    delay, sla_logit = model(
        torch.zeros((2, 32)),
        categories(2),
        torch.zeros((2, 384)),
        torch.tensor([False, True]),
    )

    assert delay.shape == (2,)
    assert sla_logit.shape == (2,)
    assert torch.isfinite(delay).all()
    assert torch.isfinite(sla_logit).all()


def test_single_order_in_evaluation_mode() -> None:
    model = OrderPulseNet(vocab_sizes())
    model.eval()

    with torch.no_grad():
        delay, sla_logit = model(
            torch.zeros((1, 32)),
            categories(1),
            torch.zeros((1, 384)),
            torch.tensor([False]),
        )

    assert delay.shape == (1,)
    assert sla_logit.shape == (1,)


def test_unavailable_text_does_not_change_predictions() -> None:
    torch.manual_seed(42)

    model = OrderPulseNet(vocab_sizes())
    model.eval()

    first_text = torch.zeros((2, 384))
    changed_text = first_text.clone()
    changed_text[0] = 1000.0

    mask = torch.tensor([False, True])

    with torch.no_grad():
        first = model(
            torch.zeros((2, 32)),
            categories(2),
            first_text,
            mask,
        )
        second = model(
            torch.zeros((2, 32)),
            categories(2),
            changed_text,
            mask,
        )

    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])


def test_rejects_missing_category() -> None:
    model = OrderPulseNet(vocab_sizes())
    inputs = categories(2)
    del inputs["rider"]

    with pytest.raises(ValueError, match="category tensors"):
        model(
            torch.zeros((2, 32)),
            inputs,
            torch.zeros((2, 384)),
            torch.tensor([False, False]),
        )


def test_rejects_wrong_dense_shape() -> None:
    model = OrderPulseNet(vocab_sizes())

    with pytest.raises(ValueError, match="dense feature shape"):
        model(
            torch.zeros((2, 8)),
            categories(2),
            torch.zeros((2, 384)),
            torch.tensor([False, False]),
        )


def test_rejects_nonboolean_text_mask() -> None:
    model = OrderPulseNet(vocab_sizes())

    with pytest.raises(ValueError, match="boolean batch mask"):
        model(
            torch.zeros((2, 32)),
            categories(2),
            torch.zeros((2, 384)),
            torch.tensor([0, 1]),
        )


def test_rejects_nonfinite_dense_values() -> None:
    model = OrderPulseNet(vocab_sizes())
    dense = torch.zeros((2, 32))
    dense[0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        model(
            dense,
            categories(2),
            torch.zeros((2, 384)),
            torch.tensor([False, False]),
        )


def test_rejects_incomplete_vocabularies() -> None:
    sizes = vocab_sizes()
    del sizes["zone"]

    with pytest.raises(ValueError, match="all category names"):
        OrderPulseNet(sizes)
