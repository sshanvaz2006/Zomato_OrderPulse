"""Tests for the preliminary OrderDataset using fictional tensors."""

import pytest
import torch
from torch.utils.data import DataLoader

from orderpulse.models.dataset import OrderDataset
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet


def make_dataset() -> OrderDataset:
    """Create four fictional orders."""
    count = 4

    return OrderDataset(
        dense=torch.zeros((count, 32), dtype=torch.float32),
        categories={
            name: torch.ones(count, dtype=torch.long)
            for name in CATEGORY_ORDER
        },
        text_embedding=torch.zeros((count, 384), dtype=torch.float32),
        text_available=torch.zeros(count, dtype=torch.bool),
        delay_target=torch.tensor([1.0, 2.0, 3.0, 4.0]),
        breach_target=torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )


def test_one_sample_has_expected_shapes() -> None:
    dataset = make_dataset()
    sample = dataset[0]

    assert len(dataset) == 4
    assert sample["dense"].shape == (32,)
    assert sample["text_embedding"].shape == (384,)
    assert sample["text_available"].shape == ()
    assert sample["delay_target"].shape == ()
    assert sample["breach_target"].shape == ()
    assert set(sample["categories"]) == set(CATEGORY_ORDER)


def test_dataloader_batch_passes_through_network() -> None:
    dataset = make_dataset()
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))

    model = OrderPulseNet({name: 4 for name in CATEGORY_ORDER})
    model.eval()

    with torch.no_grad():
        delay, breach_logit = model(
            batch["dense"],
            batch["categories"],
            batch["text_embedding"],
            batch["text_available"],
        )

    assert delay.shape == (2,)
    assert breach_logit.shape == (2,)
    assert batch["delay_target"].shape == (2,)
    assert batch["breach_target"].shape == (2,)
    assert torch.isfinite(delay).all()
    assert torch.isfinite(breach_logit).all()


def test_rejects_wrong_dense_shape() -> None:
    dataset = make_dataset()

    with pytest.raises(ValueError, match="dense must have shape"):
        OrderDataset(
            dense=torch.zeros((4, 8), dtype=torch.float32),
            categories=dataset.categories,
            text_embedding=dataset.text_embedding,
            text_available=dataset.text_available,
            delay_target=dataset.delay_target,
            breach_target=dataset.breach_target,
        )


def test_rejects_invalid_breach_target() -> None:
    dataset = make_dataset()

    with pytest.raises(ValueError, match="only 0 or 1"):
        OrderDataset(
            dense=dataset.dense,
            categories=dataset.categories,
            text_embedding=dataset.text_embedding,
            text_available=dataset.text_available,
            delay_target=dataset.delay_target,
            breach_target=torch.tensor([0.0, 1.0, 2.0, 0.0]),
        )
