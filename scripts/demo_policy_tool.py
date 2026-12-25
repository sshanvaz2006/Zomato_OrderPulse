"""Demonstrate the policy tool using fictional clauses."""

import asyncio

from sentence_transformers import SentenceTransformer

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.policy_tool import PolicySearchHandler
from orderpulse.rag.chunker import chunk_markdown
from orderpulse.rag.embedder import SentenceQueryEmbedder
from orderpulse.rag.retriever import HybridRetriever


async def main() -> None:
    """Build a tiny fictional index and call the policy tool."""
    sample = """## DEMO-1.1 Late delivery example
Fictional example: a parcel arrived after its estimated time.

## DEMO-1.2 Cold food example
Fictional example: food reached a customer at a low temperature.

## DEMO-1.3 Missing item example
Fictional example: an item was missing from a delivery.
"""

    print("\n=== FICTIONAL POLICY TOOL DEMO ===")
    print("These examples are not official policies.")
    print("Loading the multilingual model from the local cache...")

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu",
        local_files_only=True,
    )

    chunks = chunk_markdown(sample, section="demo")

    # Index vectors are generated once for this in-memory demo.
    vectors = model.encode(
        [f"{chunk.title}. {chunk.text}" for chunk in chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    retriever = HybridRetriever(chunks, vectors, alpha=0.7)
    query_embedder = SentenceQueryEmbedder(model)
    handler = PolicySearchHandler(retriever, query_embedder)

    dispatcher = ToolDispatcher({"search_zomato_policy_rag": handler})
    budget = ToolBudget()

    query = "food arrived cold"

    result = await dispatcher.call(
        "search_zomato_policy_rag",
        {"query": query, "k": 3},
        budget,
    )

    returned_chunks = result["chunks"]

    if not isinstance(returned_chunks, list):
        raise ValueError("Unexpected policy-tool response")

    print(f"\nQuery: {query}")
    print(f"Tool calls used: {budget.used}")
    print(f"Policy verified: {result['policy_verified']}")
    print("Ranked fictional examples:")

    for rank, item in enumerate(returned_chunks, start=1):
        print(
            f"{rank}. {item['clause_id']} | "
            f"score={item['score']:.4f}"
        )

    print("\nDemo only: no policy decision or credit was issued.")
    print("No index or model was saved by this script.")


if __name__ == "__main__":
    asyncio.run(main())
