"""Preliminary, unverified policy-search tool handler."""

import asyncio
from typing import Protocol

import numpy.typing as npt

from orderpulse.agent.dispatcher import ToolUnavailableError
from orderpulse.agent.tool_schemas import SearchPolicyArgs, ToolArguments
from orderpulse.rag.retriever import HybridRetriever


class QueryEmbedder(Protocol):
    """Interface for turning one query into a vector."""

    def embed_query(self, query: str) -> npt.ArrayLike:
        """Return an embedding for the query."""
        ...


class PolicySearchHandler:
    """Search an unverified index without authorising any action."""

    def __init__(
        self,
        retriever: HybridRetriever,
        embedder: QueryEmbedder,
    ) -> None:
        """Store the in-memory retriever and query embedder."""
        self._retriever = retriever
        self._embedder = embedder

    async def __call__(self, args: ToolArguments) -> dict[str, object]:
        """Run retrieval off the event loop and return labelled results."""
        if not isinstance(args, SearchPolicyArgs):
            raise TypeError("Policy search requires SearchPolicyArgs")

        if args.is_gold:
            raise ToolUnavailableError("Gold-specific retrieval is not configured")

        def search() -> dict[str, object]:
            query_vector = self._embedder.embed_query(args.query)

            results = self._retriever.search(
                query=args.query,
                query_vector=query_vector,
                k=args.k,
                section=args.section,
            )

            chunks: list[dict[str, object]] = [
                {
                    "clause_id": result.chunk.clause_id,
                    "section": result.chunk.section,
                    "text": result.chunk.text,
                    "max_credit_inr": result.chunk.max_credit_inr,
                    "score": result.score,
                }
                for result in results
            ]

            return {
                "policy_verified": False,
                "chunks": chunks,
            }

        return await asyncio.to_thread(search)
