"""Tensor dataset for preliminary OrderPulseNet experiments."""

from collections.abc import Mapping
from typing import TypedDict

import torch
from torch.utils.data import Dataset

from orderpulse.models.network import CATEGORY_ORDER


class OrderSample(TypedDict):
    """Inputs and provisional targets for one order."""

    dense: torch.Tensor
    categories: dict[str, torch.Tensor]
    text_embedding: torch.Tensor
    text_available: torch.Tensor
    delay_target: torch.Tensor
    breach_target: torch.Tensor


class OrderDataset(Dataset[OrderSample]):
    """Hold prepared tensors without fitting preprocessing or reading files."""

    def __init__(
        self,
        dense: torch.Tensor,
        categories: Mapping[str, torch.Tensor],
        text_embedding: torch.Tensor,
        text_available: torch.Tensor,
        delay_target: torch.Tensor,
        breach_target: torch.Tensor,
    ) -> None:
        if dense.ndim != 2 or dense.shape[1] != 32:
            raise ValueError("dense must have shape [N, 32]")

        count = dense.shape[0]

        if count < 1:
            raise ValueError("Dataset must contain at least one order")

        if dense.dtype != torch.float32 or not bool(torch.isfinite(dense).all()):
            raise ValueError("dense must contain finite float32 values")

        if set(categories) != set(CATEGORY_ORDER):
            raise ValueError("All category tensors are required")

        for name in CATEGORY_ORDER:
            values = categories[name]
            if (
                values.ndim != 1
                or values.shape[0] != count
                or values.dtype != torch.long
            ):
                raise ValueError(f"Invalid category tensor: {name}")
            if bool((values < 0).any()):
                raise ValueError(f"Negative category index: {name}")

        if text_embedding.shape != (count, 384):
            raise ValueError("text_embedding must have shape [N, 384]")

        if (
            text_embedding.dtype != torch.float32
            or not bool(torch.isfinite(text_embedding).all())
        ):
            raise ValueError("text_embedding must contain finite float32 values")

        if text_available.shape != (count,) or text_available.dtype != torch.bool:
            raise ValueError("text_available must be a boolean tensor of shape [N]")

        for name, target in (
            ("delay_target", delay_target),
            ("breach_target", breach_target),
        ):
            if (
                target.shape != (count,)
                or target.dtype != torch.float32
                or not bool(torch.isfinite(target).all())
            ):
                raise ValueError(f"{name} must contain N finite float32 values")

        if not bool(((breach_target == 0) | (breach_target == 1)).all()):
            raise ValueError("breach_target must contain only 0 or 1")

        self.dense = dense
        self.categories = dict(categories)
        self.text_embedding = text_embedding
        self.text_available = text_available
        self.delay_target = delay_target
        self.breach_target = breach_target

    def __len__(self) -> int:
        return int(self.dense.shape[0])

    def __getitem__(self, index: int) -> OrderSample:
        return {
            "dense": self.dense[index],
            "categories": {
                name: self.categories[name][index] for name in CATEGORY_ORDER
            },
            "text_embedding": self.text_embedding[index],
            "text_available": self.text_available[index],
            "delay_target": self.delay_target[index],
            "breach_target": self.breach_target[index],
        }
