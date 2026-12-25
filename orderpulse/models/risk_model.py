"""Preliminary multi-input, multi-task risk model."""

import torch
from torch import nn


class RiskModel(nn.Module):
    """Predict delay and an SLA-breach logit from order features."""

    def __init__(
        self,
        numeric_features: int,
        restaurant_vocab_size: int,
        zone_vocab_size: int,
    ) -> None:
        """Create embeddings and shared layers.

        Vocabulary sizes must include index zero for missing or unknown values.
        """
        super().__init__()

        if min(numeric_features, restaurant_vocab_size, zone_vocab_size) < 1:
            raise ValueError("Feature and vocabulary sizes must be positive.")

        self.restaurant_embedding = nn.Embedding(restaurant_vocab_size, 8)
        self.zone_embedding = nn.Embedding(zone_vocab_size, 4)

        self.shared = nn.Sequential(
            nn.Linear(numeric_features + 8 + 4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

        self.delay_head = nn.Linear(16, 1)
        self.sla_head = nn.Linear(16, 1)

    def forward(
        self,
        numeric: torch.Tensor,
        restaurant_index: torch.Tensor,
        zone_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one delay prediction and one SLA logit per order."""
        restaurant = self.restaurant_embedding(restaurant_index)
        zone = self.zone_embedding(zone_index)

        combined = torch.cat([numeric, restaurant, zone], dim=1)
        shared_features = self.shared(combined)

        delay = self.delay_head(shared_features).squeeze(-1)
        sla_logit = self.sla_head(shared_features).squeeze(-1)

        return delay, sla_logit
