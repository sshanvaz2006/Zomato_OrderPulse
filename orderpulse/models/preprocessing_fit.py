"""Fit preliminary preprocessing metadata on supplied training rows."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from orderpulse.features.encoding import CATEGORY_COLUMNS, CategoryEncoder
from orderpulse.features.model_inputs import select_candidate_features
from orderpulse.models.preprocessing_state import PreprocessingState


def fit_preprocessing_state(training_rows: pd.DataFrame) -> PreprocessingState:
    """Fit imputation, scaling and category mappings on training rows only.

    The caller is responsible for making the chronological split first.
    Labels and post-placement information must not be supplied as features.
    """
    if training_rows.empty:
        raise ValueError("Training rows must not be empty")

    features = select_candidate_features(training_rows)

    numeric_columns = [
        column for column in features.columns if column not in CATEGORY_COLUMNS
    ]

    if len(numeric_columns) != 8:
        raise ValueError("Expected eight preliminary numeric features")

    numeric = features.loc[:, numeric_columns].apply(
        pd.to_numeric,
        errors="raise",
    )

    if numeric.isna().all().any():
        raise ValueError("A numeric feature has no observed training values")

    raw = numeric.to_numpy(dtype="float64", na_value=np.nan)

    if np.isinf(raw).any():
        raise ValueError("Training numeric features must not contain infinity")

    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(numeric)

    scaler = StandardScaler()
    scaler.fit(imputed)

    encoder = CategoryEncoder().fit(features)

    return PreprocessingState(
        feature_names=tuple(numeric_columns),
        imputer_medians=tuple(float(value) for value in imputer.statistics_),
        scaler_means=tuple(float(value) for value in scaler.mean_),
        scaler_scales=tuple(float(value) for value in scaler.scale_),
        category_mappings={
            name: dict(mapping)
            for name, mapping in encoder.mappings.items()
        },
    )
