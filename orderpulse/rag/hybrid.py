"""Hybrid policy-retrieval score calculations."""

import numpy as np
import numpy.typing as npt


def hybrid_scores(
    cosine_scores: npt.ArrayLike,
    bm25_scores: npt.ArrayLike,
    alpha: float = 0.7,
) -> npt.NDArray[np.float64]:
    """Combine cosine similarity and min-max-normalised BM25 scores.

    If all BM25 scores are equal, their normalised contribution is zero.
    Alpha values from 0 to 1 also support the PRD's comparison runs.
    """
    cosine = np.asarray(cosine_scores, dtype=np.float64)
    bm25 = np.asarray(bm25_scores, dtype=np.float64)

    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    if cosine.ndim != 1 or bm25.ndim != 1 or cosine.shape != bm25.shape:
        raise ValueError("Score arrays must be one-dimensional and have matching lengths")

    if not np.isfinite(cosine).all() or not np.isfinite(bm25).all():
        raise ValueError("Scores must be finite")

    if cosine.size == 0:
        return np.asarray([], dtype=np.float64)

    low = float(bm25.min())
    high = float(bm25.max())

    if high == low:
        normalized_bm25 = np.zeros_like(bm25)
    else:
        normalized_bm25 = (bm25 - low) / (high - low)

    combined = alpha * cosine + (1.0 - alpha) * normalized_bm25
    return np.asarray(combined, dtype=np.float64)
