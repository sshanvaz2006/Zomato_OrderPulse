"""Vector similarity calculations for policy retrieval."""

import numpy as np
import numpy.typing as npt


def l2_normalize(vector: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return a normalised one-dimensional vector.

    Empty, non-finite and zero vectors are rejected.
    """
    values = np.asarray(vector, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Vector must be a non-empty one-dimensional array.")

    if not np.isfinite(values).all():
        raise ValueError("Vector must contain only finite values.")

    # Scaling first helps avoid overflow for very large values.
    scale = np.max(np.abs(values))

    if scale == 0:
        raise ValueError("Cannot normalise a zero vector.")

    scaled = values / scale
    norm = np.sqrt(np.sum(scaled * scaled))

    return np.asarray(scaled / norm, dtype=np.float64)


def cosine_similarity(first: npt.ArrayLike, second: npt.ArrayLike) -> float:
    """Return cosine similarity for two nonzero vectors of equal length."""
    left = l2_normalize(first)
    right = l2_normalize(second)

    if left.shape != right.shape:
        raise ValueError("Vectors must have the same length.")

    # The dot product of two unit vectors is their cosine similarity.
    return float(np.sum(left * right))
