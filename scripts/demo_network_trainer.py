"""End-to-end trainer and checkpoint demo using fictional data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from orderpulse.models.checkpoint import load_model_weights, save_model_weights
from orderpulse.models.dataset import OrderDataset
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.trainer import Trainer


def make_fictional_dataset(count: int, seed: int) -> OrderDataset:
    """Generate fictional inputs and targets for a wiring demonstration."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.randn(count, 32, generator=generator)

    return OrderDataset(
        dense=dense,
        categories={
            name: torch.ones(count, dtype=torch.long)
            for name in CATEGORY_ORDER
        },
        text_embedding=torch.zeros(count, 384),
        text_available=torch.zeros(count, dtype=torch.bool),
        delay_target=dense[:, 0] * 5.0,
        breach_target=(dense[:, 0] > 0).to(torch.float32),
    )


def main() -> None:
    """Train briefly, then verify a temporary weight-checkpoint round trip."""
    torch.manual_seed(42)
    torch.set_num_threads(1)

    train_data = make_fictional_dataset(count=32, seed=42)
    validation_data = make_fictional_dataset(count=16, seed=43)

    positives = int(train_data.breach_target.sum().item())
    negatives = len(train_data) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("The fictional training data needs both classes")

    positive_weight = negatives / positives

    train_loader = DataLoader(
        train_data,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=8,
        shuffle=False,
    )

    vocab_sizes = {name: 4 for name in CATEGORY_ORDER}
    model = OrderPulseNet(vocab_sizes)

    trainer = Trainer(
        model,
        positive_weight=positive_weight,
        max_epochs=5,
        patience=3,
    )
    result = trainer.fit(train_loader, validation_loader)

    print("=== FICTIONAL TRAINING DEMO ===")
    print("Training rows:", len(train_data))
    print("Validation rows:", len(validation_data))
    print(f"Training-only positive weight: {positive_weight:.3f}")

    for record in result.history:
        print(
            f"Epoch {record.epoch}: "
            f"train={record.training.combined:.4f}, "
            f"validation={record.validation.combined:.4f}"
        )

    print("Best epoch:", result.best_epoch)
    print(f"Best validation loss: {result.best_validation_loss:.4f}")
    print("Stopped early:", result.stopped_early)

    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.pt"

        save_model_weights(model, checkpoint)

        restored = OrderPulseNet(vocab_sizes)
        load_model_weights(restored, checkpoint)

        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[name])

        print("Temporary weight round trip: passed")

    print("Temporary checkpoint removed.")
    print("Fictional data only; no real model or results saved.")


if __name__ == "__main__":
    main()
