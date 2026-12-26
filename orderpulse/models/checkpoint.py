"""Save and load preliminary model weights."""

from pathlib import Path

import torch

from orderpulse.models.network import OrderPulseNet


def save_model_weights(model: OrderPulseNet, path: Path) -> None:
    """Save weights without overwriting an existing file.

    This does not save preprocessing, configuration, or optimizer state.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents accidentally overwriting a checkpoint.
    with path.open("xb") as handle:
        torch.save(model.state_dict(), handle)


def load_model_weights(model: OrderPulseNet, path: Path) -> None:
    """Load weights from a trusted file into a matching model."""
    loaded = torch.load(path, map_location="cpu", weights_only=True)

    if not isinstance(loaded, dict):
        raise TypeError("Checkpoint must contain a weights dictionary")

    weights: dict[str, torch.Tensor] = {}

    for key, value in loaded.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("Checkpoint contains invalid weights")
        weights[key] = value

    model.load_state_dict(weights, strict=True)
    model.eval()
