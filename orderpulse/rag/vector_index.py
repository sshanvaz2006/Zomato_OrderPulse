"""FAISS exact cosine index for semantic retrieval."""

import faiss
import numpy as np
import numpy.typing as npt


class VectorIndex:
    """Store nonzero vectors and return scores in insertion order."""

    def __init__(self, vectors: npt.ArrayLike) -> None:
        """Normalise and index a non-empty matrix of vectors."""
        values = np.asarray(vectors, dtype=np.float32)

        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("vectors must be a non-empty two-dimensional array")

        if not np.isfinite(values).all():
            raise ValueError("vectors must be finite")

        norms = np.linalg.norm(values, axis=1, keepdims=True)

        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("vector norms must be finite and nonzero")

        normalized = np.ascontiguousarray(values / norms, dtype=np.float32)

        self.dimension = int(values.shape[1])
        self.size = int(values.shape[0])
        self._index = faiss.IndexFlatIP(self.dimension)
        self._index.add(normalized)

    def score(self, query: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Return a cosine score for every vector in insertion order."""
        values = np.asarray(query, dtype=np.float32)

        if values.ndim != 1 or values.size != self.dimension:
            raise ValueError("query must be one-dimensional with matching dimension")

        if not np.isfinite(values).all():
            raise ValueError("query must be finite")

        norm = float(np.linalg.norm(values))

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("query norm must be finite and nonzero")

        normalized = np.ascontiguousarray(
            (values / norm).reshape(1, -1),
            dtype=np.float32,
        )

        scores, indices = self._index.search(normalized, self.size)

        # FAISS returns ranked results. Restore original insertion order.
        result = np.empty(self.size, dtype=np.float64)
        result[indices[0]] = scores[0]

        return result
