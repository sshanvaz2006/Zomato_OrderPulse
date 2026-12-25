"""Preliminary implementation of the PRD's OrderPulseNet architecture."""

from collections.abc import Mapping

import torch
from torch import nn

CATEGORY_ORDER = (
    "restaurant",
    "zone",
    "rider",
    "city",
    "weather",
    "traffic",
    "vehicle",
)


class OrderPulseNet(nn.Module):
    """Multi-input network with delay and SLA-breach heads."""

    def __init__(
        self,
        vocab_sizes: Mapping[str, int],
        dense_features: int = 32,
        text_features: int = 384,
    ) -> None:
        """Create the network.

        Every vocabulary size includes index 0 for missing or unknown values.
        Inputs must be checked for availability at prediction time upstream.
        """
        super().__init__()

        if set(vocab_sizes) != set(CATEGORY_ORDER):
            raise ValueError("Vocabulary sizes must contain all category names")

        if any(size < 1 for size in vocab_sizes.values()):
            raise ValueError("Vocabulary sizes must be positive")

        if dense_features < 1 or text_features < 1:
            raise ValueError("Feature dimensions must be positive")

        self.dense_features = dense_features
        self.text_features = text_features

        embedding_dimensions = {
            "restaurant": 24,
            "zone": 12,
            "rider": 16,
            "city": min(50, (vocab_sizes["city"] + 1) // 2),
            "weather": min(50, (vocab_sizes["weather"] + 1) // 2),
            "traffic": min(50, (vocab_sizes["traffic"] + 1) // 2),
            "vehicle": min(50, (vocab_sizes["vehicle"] + 1) // 2),
        }

        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(
                    vocab_sizes[name],
                    embedding_dimensions[name],
                    padding_idx=0,
                )
                for name in CATEGORY_ORDER
            }
        )

        self.dense_norm = nn.BatchNorm1d(dense_features)
        self.text_projection = nn.Linear(text_features, 32)

        combined_features = (
            dense_features + 32 + sum(embedding_dimensions.values())
        )

        self.shared = nn.Sequential(
            nn.Linear(combined_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.delay_head = nn.Linear(128, 1)
        self.sla_head = nn.Linear(128, 1)

    def forward(
        self,
        dense: torch.Tensor,
        categories: Mapping[str, torch.Tensor],
        text_embedding: torch.Tensor,
        text_available: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return delay predictions and SLA logits for one batch."""
        if dense.ndim != 2 or dense.shape[1] != self.dense_features:
            raise ValueError("Unexpected dense feature shape")

        batch_size = dense.shape[0]

        if batch_size < 1:
            raise ValueError("Batch must contain at least one order")

        if not bool(torch.isfinite(dense).all()):
            raise ValueError("Dense features must be finite")

        if set(categories) != set(CATEGORY_ORDER):
            raise ValueError("All category tensors are required")

        if (
            text_embedding.ndim != 2
            or text_embedding.shape[0] != batch_size
            or text_embedding.shape[1] != self.text_features
        ):
            raise ValueError("Unexpected text embedding shape")

        if (
            text_available.ndim != 1
            or text_available.shape[0] != batch_size
            or text_available.dtype != torch.bool
        ):
            raise ValueError("text_available must be a boolean batch mask")

        # Unavailable text cannot affect predictions.
        masked_text = torch.where(
            text_available.unsqueeze(1),
            text_embedding,
            torch.zeros_like(text_embedding),
        )

        if not bool(torch.isfinite(masked_text).all()):
            raise ValueError("Available text embeddings must be finite")

        parts: list[torch.Tensor] = [
            self.dense_norm(dense),
            self.text_projection(masked_text),
        ]

        for name in CATEGORY_ORDER:
            indices = categories[name]

            if (
                indices.ndim != 1
                or indices.shape[0] != batch_size
                or indices.dtype != torch.long
            ):
                raise ValueError(f"Invalid category tensor: {name}")

            parts.append(self.embeddings[name](indices))

        combined = torch.cat(parts, dim=1)
        shared_features = self.shared(combined)

        delay = self.delay_head(shared_features).squeeze(-1)
        sla_logit = self.sla_head(shared_features).squeeze(-1)

        return delay, sla_logit
