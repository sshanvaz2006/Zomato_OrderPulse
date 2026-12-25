"""Calibration metrics for binary SLA predictions."""

import numpy as np
import numpy.typing as npt


def expected_calibration_error(
    probabilities: npt.ArrayLike,
    labels: npt.ArrayLike,
    bins: int = 10,
) -> float:
    """Calculate equal-width ECE for binary predictions."""
    probs = np.asarray(probabilities, dtype=np.float64)
    actual = np.asarray(labels, dtype=np.float64)

    if bins < 1:
        raise ValueError("bins must be positive")

    if probs.ndim != 1 or actual.ndim != 1 or probs.size == 0:
        raise ValueError("Inputs must be non-empty one-dimensional arrays")

    if probs.shape != actual.shape:
        raise ValueError("Inputs must have matching lengths")

    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("Probabilities must be finite and between 0 and 1")

    if not np.isin(actual, [0.0, 1.0]).all():
        raise ValueError("Labels must be binary")

    # Probability 1.0 belongs in the final bin.
    membership = np.minimum((probs * bins).astype(int), bins - 1)

    error = 0.0

    for index in range(bins):
        mask = membership == index
        count = int(mask.sum())

        if count:
            confidence = float(probs[mask].mean())
            observed_rate = float(actual[mask].mean())
            error += (count / probs.size) * abs(observed_rate - confidence)

    return error
