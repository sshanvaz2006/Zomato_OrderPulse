"""Preliminary CPU trainer for OrderPulseNet."""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from orderpulse.models.dataset import OrderSample
from orderpulse.models.network import OrderPulseNet


@dataclass(frozen=True)
class EpochLoss:
    """Mean losses for an epoch."""

    combined: float
    delay: float
    breach: float


@dataclass(frozen=True)
class EpochRecord:
    """Training and validation losses for one epoch."""

    epoch: int
    training: EpochLoss
    validation: EpochLoss


@dataclass(frozen=True)
class TrainingResult:
    """History and best-validation information."""

    history: list[EpochRecord]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool


class Trainer:
    """Train on CPU and restore the best in-memory validation weights.

    The caller must supply separate training and validation datasets.
    Preprocessing and positive-class weight must be fitted or calculated
    from training data only.
    """

    def __init__(
        self,
        model: OrderPulseNet,
        positive_weight: float,
        learning_rate: float = 0.001,
        classification_weight: float = 5.0,
        patience: int = 5,
        max_epochs: int = 30,
    ) -> None:
        for name, value in (
            ("positive_weight", positive_weight),
            ("learning_rate", learning_rate),
            ("classification_weight", classification_weight),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

        if patience < 1 or max_epochs < 1:
            raise ValueError("patience and max_epochs must be positive")

        if any(parameter.device.type != "cpu" for parameter in model.parameters()):
            raise ValueError("This preliminary trainer supports CPU models only")

        self.model = model
        self.classification_weight = classification_weight
        self.patience = patience
        self.max_epochs = max_epochs

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            patience=2,
        )
        self.delay_loss = nn.HuberLoss()
        self.breach_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight, dtype=torch.float32)
        )

    def _run_epoch(
        self,
        loader: DataLoader[OrderSample],
        training: bool,
    ) -> EpochLoss:
        """Return sample-weighted mean losses for one loader."""
        self.model.train(training)

        total_count = 0
        combined_total = 0.0
        delay_total = 0.0
        breach_total = 0.0

        for batch in loader:
            count = int(batch["dense"].shape[0])

            if training and count < 2:
                raise ValueError(
                    "Training batches need at least two rows for BatchNorm"
                )

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                delay_prediction, breach_logit = self.model(
                    batch["dense"],
                    batch["categories"],
                    batch["text_embedding"],
                    batch["text_available"],
                )

                delay_loss = self.delay_loss(
                    delay_prediction,
                    batch["delay_target"],
                )
                breach_loss = self.breach_loss(
                    breach_logit,
                    batch["breach_target"],
                )
                combined_loss = (
                    delay_loss + self.classification_weight * breach_loss
                )

                if not bool(torch.isfinite(combined_loss)):
                    raise ValueError("Non-finite loss encountered")

                if training:
                    combined_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=True,
                    )
                    self.optimizer.step()

            total_count += count
            combined_total += combined_loss.item() * count
            delay_total += delay_loss.item() * count
            breach_total += breach_loss.item() * count

        if total_count == 0:
            raise ValueError("DataLoader must contain at least one order")

        return EpochLoss(
            combined=combined_total / total_count,
            delay=delay_total / total_count,
            breach=breach_total / total_count,
        )

    def fit(
        self,
        train_loader: DataLoader[OrderSample],
        validation_loader: DataLoader[OrderSample],
    ) -> TrainingResult:
        """Train, stop on validation loss, and restore the best weights."""
        history: list[EpochRecord] = []
        best_loss = float("inf")
        best_epoch = 0
        best_state = deepcopy(self.model.state_dict())
        epochs_without_improvement = 0

        for epoch in range(1, self.max_epochs + 1):
            training = self._run_epoch(train_loader, training=True)
            validation = self._run_epoch(validation_loader, training=False)

            history.append(
                EpochRecord(
                    epoch=epoch,
                    training=training,
                    validation=validation,
                )
            )

            self.scheduler.step(validation.combined)

            if validation.combined < best_loss:
                best_loss = validation.combined
                best_epoch = epoch
                best_state = deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.patience:
                break

        self.model.load_state_dict(best_state)
        self.model.eval()

        return TrainingResult(
            history=history,
            best_epoch=best_epoch,
            best_validation_loss=best_loss,
            stopped_early=len(history) < self.max_epochs,
        )
