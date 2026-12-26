"""Train and save a preliminary CPU model using provisional labels."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
)
from torch.utils.data import DataLoader

from orderpulse.data.splits import split_by_date
from orderpulse.models.checkpoint import load_model_weights, save_model_weights
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.preprocessing_state import (
    load_preprocessing_state,
    save_preprocessing_state,
)
from orderpulse.models.trainer import Trainer
from scripts.train_orderpulse_preliminary import labelled_rows, make_dataset

SOURCE = Path("data/processed/orders_interim.parquet")
OUTPUT = Path("artifacts/models/preliminary_cpu_v1")


def write_json(path: Path, content: dict[str, object]) -> None:
    """Write JSON exclusively, rejecting non-finite values."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> None:
    """Train, evaluate on validation, save and verify a preliminary model."""
    if not SOURCE.is_file():
        raise FileNotFoundError("Interim orders file was not found")

    if OUTPUT.exists():
        raise FileExistsError("Output directory exists; refusing to overwrite")

    torch.manual_seed(42)
    torch.set_num_threads(4)

    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    orders = pd.read_parquet(SOURCE)
    train, validation, _, _ = split_by_date(orders)

    train = labelled_rows(train)
    validation = labelled_rows(validation)

    if train.empty or validation.empty:
        raise ValueError("Training and validation rows must not be empty")

    # Fit all preprocessing only on labelled training rows.
    state = fit_preprocessing_state(train)
    train_data = make_dataset(train, state)
    validation_data = make_dataset(validation, state)

    positives = int(train_data.breach_target.sum().item())
    negatives = len(train_data) - positives

    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both SLA classes")

    positive_weight = negatives / positives
    batch_size = 256
    drop_last = len(train_data) % batch_size == 1

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(42),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
    )

    vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
    vocab_sizes["restaurant"] = len(state.category_mappings["restaurant_key"]) + 1
    vocab_sizes["zone"] = len(state.category_mappings["zone_key"]) + 1

    model = OrderPulseNet(vocab_sizes)
    trainer = Trainer(
        model,
        positive_weight=positive_weight,
        max_epochs=3,
        patience=5,
    )

    print("Training the preliminary CPU model for up to three epochs...")
    print("Training rows:", len(train_data))
    print("Validation rows:", len(validation_data))
    print("The test split will not be evaluated.")

    result = trainer.fit(train_loader, validation_loader)

    delay_batches: list[torch.Tensor] = []
    probability_batches: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in validation_loader:
            delay, breach_logit = model(
                batch["dense"],
                batch["categories"],
                batch["text_embedding"],
                batch["text_available"],
            )
            delay_batches.append(delay)
            probability_batches.append(torch.sigmoid(breach_logit))

    predicted_delay = torch.cat(delay_batches).numpy()
    probabilities = torch.cat(probability_batches).numpy()
    actual_delay = validation_data.delay_target.numpy()
    actual_breach = validation_data.breach_target.numpy().astype(int)

    if len(np.unique(actual_breach)) != 2:
        raise ValueError("Validation labels must contain both SLA classes")

    precision, recall, _ = precision_recall_curve(actual_breach, probabilities)

    metrics: dict[str, object] = {
        "status": "preliminary_validation_only",
        "train_rows": len(train_data),
        "validation_rows": len(validation_data),
        "validation_positive_count": int(actual_breach.sum()),
        "best_epoch": result.best_epoch,
        "best_validation_combined_loss": result.best_validation_loss,
        "validation_mae_min": float(
            mean_absolute_error(actual_delay, predicted_delay)
        ),
        "validation_rmse_min": float(
            np.sqrt(mean_squared_error(actual_delay, predicted_delay))
        ),
        "validation_average_precision": float(
            average_precision_score(actual_breach, probabilities)
        ),
        "validation_trapezoidal_pr_auc": float(auc(recall, precision)),
        "validation_f1_at_uncalibrated_0_5": float(
            f1_score(actual_breach, probabilities >= 0.5, zero_division=0)
        ),
        "history": [asdict(record) for record in result.history],
        "test_evaluated": False,
        "calibrated": False,
    }

    config: dict[str, object] = {
        "status": "preliminary_not_promoted",
        "model_class": "OrderPulseNet",
        "vocab_sizes": vocab_sizes,
        "seed": 42,
        "batch_size": batch_size,
        "max_epochs": 3,
        "positive_weight_from_training": positive_weight,
        "source_file": str(SOURCE),
        "source_sha256": source_hash,
        "training_start": train["order_placed_at"].min().isoformat(),
        "training_end": train["order_placed_at"].max().isoformat(),
        "validation_start": validation["order_placed_at"].min().isoformat(),
        "validation_end": validation["order_placed_at"].max().isoformat(),
        "feature_names": list(state.feature_names),
        "dense_width": state.dense_width,
        "text_width": state.text_width,
        "text_embedding_status": "placeholder_not_real_text",
        "label_status": "synthetic_eta_and_unconfirmed_duration_origin",
        "feature_availability_verified": False,
        "calibrated": False,
        "business_threshold": None,
        "test_evaluated": False,
        "torch_version": str(torch.__version__),
    }

    # Create the directory only after training. The marker remains if a
    # write or round-trip check fails; such an artifact must not be used.
    OUTPUT.mkdir(parents=True, exist_ok=False)
    marker = OUTPUT / "INCOMPLETE.txt"
    marker.write_text(
        "Do not use: artifact creation or verification is incomplete.\n",
        encoding="utf-8",
    )

    weights_path = OUTPUT / "model.pt"
    state_path = OUTPUT / "preprocessing.json"

    save_model_weights(model, weights_path)
    save_preprocessing_state(state, state_path)
    write_json(OUTPUT / "config.json", config)
    write_json(OUTPUT / "metrics.json", metrics)

    restored_state = load_preprocessing_state(state_path)

    if restored_state != state:
        raise ValueError("Preprocessing state did not round-trip")

    restored_model = OrderPulseNet(vocab_sizes)
    load_model_weights(restored_model, weights_path)

    sample = next(iter(validation_loader))
    with torch.no_grad():
        original_outputs = model(
            sample["dense"],
            sample["categories"],
            sample["text_embedding"],
            sample["text_available"],
        )
        restored_outputs = restored_model(
            sample["dense"],
            sample["categories"],
            sample["text_embedding"],
            sample["text_available"],
        )

    for original, restored in zip(original_outputs, restored_outputs, strict=True):
        torch.testing.assert_close(original, restored)

    marker.unlink()

    print("\nPRELIMINARY ARTIFACT SAVED AND ROUND-TRIP CHECKED")
    print("Directory:", OUTPUT)
    print("Best epoch:", result.best_epoch)
    print(f"Validation MAE: {metrics['validation_mae_min']:.4f}")
    print(f"Validation RMSE: {metrics['validation_rmse_min']:.4f}")
    print(f"Validation average precision: {metrics['validation_average_precision']:.4f}")
    print(f"Validation trapezoidal PR-AUC: {metrics['validation_trapezoidal_pr_auc']:.4f}")
    print(f"Validation F1 at uncalibrated 0.5: {metrics['validation_f1_at_uncalibrated_0_5']:.4f}")
    print("Uncalibrated; not promoted; not connected to the API.")
    print("Labels and feature availability remain provisional.")
    print("No test-set evaluation was performed.")


if __name__ == "__main__":
    main()
