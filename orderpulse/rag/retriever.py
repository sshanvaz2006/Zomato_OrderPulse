"""Preliminary hybrid retriever for policy chunks."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import numpy.typing as npt

from orderpulse.rag.bm25_index import KeywordIndex
from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.hybrid import hybrid_scores
from orderpulse.rag.vector_index import VectorIndex


@dataclass(frozen=True)
class RetrievedChunk:
    """A clause returned with its hybrid relevance score."""

    chunk: PolicyChunk
    score: float


class HybridRetriever:
    """Combine exact vector search with BM25 keyword scores."""

    def __init__(
        self,
        chunks: list[PolicyChunk],
        vectors: npt.ArrayLike,
        alpha: float = 0.7,
    ) -> None:
        """Build indices from aligned chunks and vectors."""
        if not chunks:
            raise ValueError("At least one chunk is required")

        if not isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        ids = [chunk.clause_id for chunk in chunks]

        if len(set(ids)) != len(ids):
            raise ValueError("Clause IDs must be unique")

        self._chunks = tuple(chunks)
        self._vectors = VectorIndex(vectors)

        if self._vectors.size != len(self._chunks):
            raise ValueError("Each chunk must have exactly one vector")

        texts = [f"{chunk.title} {chunk.text}" for chunk in self._chunks]
        self._keywords = KeywordIndex(texts)
        self.alpha = alpha

    def search(
        self,
        query: str,
        query_vector: npt.ArrayLike,
        k: int = 5,
        section: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to k chunks ordered by descending hybrid score."""
        if not query.strip():
            raise ValueError("Query must not be empty")

        if not 1 <= k <= 10:
            raise ValueError("k must be between 1 and 10")

        candidates = [
            index
            for index, chunk in enumerate(self._chunks)
            if section is None or chunk.section == section
        ]

        if not candidates:
            return []

        cosine = self._vectors.score(query_vector)
        bm25 = self._keywords.score(query)

        # Normalise BM25 among the candidates remaining after filtering.
        candidate_cosine = cosine[candidates]
        candidate_bm25 = bm25[candidates]
        scores = hybrid_scores(candidate_cosine, candidate_bm25, self.alpha)

        # Stable sorting keeps input order when scores are equal.
        ranking = np.argsort(-scores, kind="stable")

        results: list[RetrievedChunk] = []

        for position in ranking[:k]:
            candidate_position = int(position)
            chunk_index = candidates[candidate_position]

            results.append(
                RetrievedChunk(
                    chunk=self._chunks[chunk_index],
                    score=float(scores[candidate_position]),
                )
            )

        return results
