"""Validated query embeddings from an injected sentence encoder."""

from typing import Protocol, cast

import numpy as np
import numpy.typing as npt


class SentenceEncoder(Protocol):
    """Minimal interface required from a sentence encoder."""

    def encode(
        self,
        text: str,
        /,
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> object:
        """Encode one piece of text."""
        ...


class SentenceQueryEmbedder:
    """Prepare one validated, normalised query vector."""

    def __init__(
        self,
        encoder: SentenceEncoder,
        expected_dimension: int = 384,
    ) -> None:
        """Store an injected encoder without loading a model."""
        if expected_dimension < 1:
            raise ValueError("expected_dimension must be positive")

        self._encoder = encoder
        self._dimension = expected_dimension

    def embed_query(self, query: str) -> npt.NDArray[np.float32]:
        """Encode and validate a query of up to 300 characters."""
        if not query.strip() or len(query) > 300:
            raise ValueError("Query must contain 1 to 300 characters")

        encoded = self._encoder.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        vector = np.asarray(cast(npt.ArrayLike, encoded), dtype=np.float32)

        if vector.ndim != 1 or vector.size != self._dimension:
            raise ValueError("Unexpected embedding dimensions")

        if not np.isfinite(vector).all():
            raise ValueError("Embedding must contain finite values")

        norm = float(np.linalg.norm(vector))

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Embedding norm must be finite and nonzero")

        return np.asarray(vector / norm, dtype=np.float32)
