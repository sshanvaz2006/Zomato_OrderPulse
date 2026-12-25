"""Temperature scaling for binary model logits."""

import numpy as np
import numpy.typing as npt


def fit_temperature(
    logits: npt.ArrayLike,
    labels: npt.ArrayLike,
) -> float:
    """Fit a positive temperature on a dedicated calibration set.

    Minimise binary negative log-likelihood over a bounded range of
    log temperatures. Both label classes must be present.
    """
    values = np.asarray(logits, dtype=np.float64)
    actual = np.asarray(labels, dtype=np.float64)

    if values.ndim != 1 or actual.ndim != 1 or values.size == 0:
        raise ValueError("Inputs must be non-empty one-dimensional arrays")

    if values.shape != actual.shape:
        raise ValueError("Inputs must have matching lengths")

    if not np.isfinite(values).all():
        raise ValueError("Logits must be finite")

    if not np.isin(actual, [0.0, 1.0]).all():
        raise ValueError("Labels must be binary")

    if np.unique(actual).size != 2:
        raise ValueError("Labels must contain both binary classes")

    def negative_log_likelihood(log_temperature: float) -> float:
        temperature = np.exp(log_temperature)
        scaled = values / temperature

        # Numerically stable binary cross-entropy from logits.
        losses = np.logaddexp(0.0, scaled) - actual * scaled
        return float(np.mean(losses))

    # Search log(T) between -5 and 5 using golden-section search.
    left = -5.0
    right = 5.0
    ratio = (np.sqrt(5.0) - 1.0) / 2.0

    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)

    for _ in range(80):
        if negative_log_likelihood(x1) < negative_log_likelihood(x2):
            right = x2
            x2 = x1
            x1 = right - ratio * (right - left)
        else:
            left = x1
            x1 = x2
            x2 = left + ratio * (right - left)

    return float(np.exp((left + right) / 2.0))


def apply_temperature(
    logits: npt.ArrayLike,
    temperature: float,
) -> npt.NDArray[np.float64]:
    """Convert scaled logits into probabilities."""
    values = np.asarray(logits, dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Logits must be finite")

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")

    scaled = values / temperature

    # Stable sigmoid: exp(-log(1 + exp(-scaled))).
    probabilities = np.exp(-np.logaddexp(0.0, -scaled))
    return np.asarray(probabilities, dtype=np.float64)
