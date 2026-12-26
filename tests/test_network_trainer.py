"""Synthetic tests for the preliminary OrderPulseNet trainer."""

import pytest
import torch
from torch.utils.data import DataLoader

from orderpulse.models.dataset import OrderDataset, OrderSample
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.trainer import EpochLoss, Trainer


def make_dataset(count: int = 8) -> OrderDataset:
    """Create fictional tensors for trainer tests."""
    generator = torch.Generator().manual_seed(42)

    return OrderDataset(
        dense=torch.randn(count, 32, generator=generator),
        categories={
            name: torch.ones(count, dtype=torch.long)
            for name in CATEGORY_ORDER
        },
        text_embedding=torch.zeros(count, 384),
        text_available=torch.zeros(count, dtype=torch.bool),
        delay_target=torch.arange(count, dtype=torch.float32),
        breach_target=(torch.arange(count) % 2).to(torch.float32),
    )


def make_model() -> OrderPulseNet:
    """Create a small fictional vocabulary for every category."""
    return OrderPulseNet({name: 4 for name in CATEGORY_ORDER})


def test_trainer_runs_on_fictional_data() -> None:
    torch.manual_seed(42)

    model = make_model()
    train_loader = DataLoader(make_dataset(), batch_size=4, shuffle=False)
    validation_loader = DataLoader(make_dataset(), batch_size=4, shuffle=False)

    trainer = Trainer(
        model,
        positive_weight=1.0,
        patience=5,
        max_epochs=2,
    )
    result = trainer.fit(train_loader, validation_loader)

    assert len(result.history) == 2
    assert result.best_epoch in (1, 2)
    assert result.best_validation_loss >= 0
    assert result.stopped_early is False
    assert model.training is False


def test_rejects_single_row_training_batch() -> None:
    model = make_model()
    train_loader = DataLoader(make_dataset(5), batch_size=4, shuffle=False)
    validation_loader = DataLoader(make_dataset(4), batch_size=4)

    trainer = Trainer(model, positive_weight=1.0, max_epochs=1)

    with pytest.raises(ValueError, match="at least two rows"):
        trainer.fit(train_loader, validation_loader)


def test_rejects_invalid_class_weight() -> None:
    with pytest.raises(ValueError, match="positive_weight"):
        Trainer(make_model(), positive_weight=0.0)


def test_early_stopping_restores_best_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = make_model()
    trainer = Trainer(
        model,
        positive_weight=1.0,
        patience=2,
        max_epochs=10,
    )
    loader = DataLoader(make_dataset(), batch_size=4)

    epoch_number = 0
    validation_losses = [3.0, 1.0, 2.0, 3.0]

    def fake_epoch(
        _loader: DataLoader[OrderSample],
        training: bool,
    ) -> EpochLoss:
        nonlocal epoch_number

        if training:
            epoch_number += 1
            with torch.no_grad():
                next(model.parameters()).fill_(float(epoch_number))
            return EpochLoss(combined=1.0, delay=0.5, breach=0.1)

        loss = validation_losses[epoch_number - 1]
        return EpochLoss(combined=loss, delay=loss, breach=0.0)

    # Control the validation sequence so the test is deterministic.
    monkeypatch.setattr(trainer, "_run_epoch", fake_epoch)
    monkeypatch.setattr(trainer.scheduler, "step", lambda _loss: None)

    result = trainer.fit(loader, loader)

    assert result.best_epoch == 2
    assert result.best_validation_loss == 1.0
    assert len(result.history) == 4
    assert result.stopped_early is True

    restored_parameter = next(model.parameters()).detach()
    assert torch.all(restored_parameter == 2.0)
