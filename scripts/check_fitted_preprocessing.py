"""Check fitted preprocessing on preliminary chronological splits."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from orderpulse.data.splits import split_by_date
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet
from orderpulse.models.preprocessing_fit import fit_preprocessing_state
from orderpulse.models.preprocessing_state import (
    load_preprocessing_state,
    save_preprocessing_state,
)
from orderpulse.models.preprocessing_transform import transform_preliminary_inputs


def main() -> None:
    """Fit on training rows and check a small validation batch."""
    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    train, validation, _, _ = split_by_date(orders)

    train_mask = train["delay_min"].notna() & train["sla_breach"].notna()
    validation_mask = (
        validation["delay_min"].notna() & validation["sla_breach"].notna()
    )

    train = train.loc[train_mask].copy()
    validation = validation.loc[validation_mask].copy()

    if len(validation) < 16:
        raise ValueError("At least 16 labelled validation rows are required")

    # Only training rows are used to fit the preprocessing state.
    state = fit_preprocessing_state(train)

    # The transformation receives candidate columns, not target columns.
    validation_features = select_candidate_features(validation).iloc[:16].copy()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "preprocessing.json"

        save_preprocessing_state(state, path)
        restored = load_preprocessing_state(path)

        before = transform_preliminary_inputs(validation_features, state)
        after = transform_preliminary_inputs(validation_features, restored)

        torch.testing.assert_close(before.dense, after.dense)

        for name in CATEGORY_ORDER:
            torch.testing.assert_close(before.categories[name], after.categories[name])

        vocab_sizes = {name: 1 for name in CATEGORY_ORDER}
        vocab_sizes["restaurant"] = (
            len(restored.category_mappings["restaurant_key"]) + 1
        )
        vocab_sizes["zone"] = len(restored.category_mappings["zone_key"]) + 1

        model = OrderPulseNet(vocab_sizes)
        model.eval()

        with torch.no_grad():
            delay, breach_logit = model(
                after.dense,
                after.categories,
                after.text_embedding,
                after.text_available,
            )

        print("=== PRELIMINARY PREPROCESSING CHECK ===")
        print("Labelled training rows used for fitting:", len(train))
        print("Labelled validation rows available:", len(validation))
        print("Validation rows checked:", len(validation_features))
        print("Numeric features:", len(restored.feature_names))
        print("Dense shape:", tuple(after.dense.shape))
        print("Saved and restored transformations match: True")
        print("Untrained delay output shape:", tuple(delay.shape))
        print("Untrained breach-logit shape:", tuple(breach_logit.shape))
        print(
            "Untrained outputs finite:",
            bool(torch.isfinite(delay).all() and torch.isfinite(breach_logit).all()),
        )

    print("Temporary preprocessing JSON removed.")
    print("No model trained and no test-set rows used.")
    print("Feature availability and labels remain provisional.")


if __name__ == "__main__":
    main()
