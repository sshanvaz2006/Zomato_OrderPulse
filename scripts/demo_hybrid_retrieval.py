"""Demonstrate hybrid retrieval using fictional example clauses."""

from sentence_transformers import SentenceTransformer

from orderpulse.rag.chunker import chunk_markdown
from orderpulse.rag.retriever import HybridRetriever


def main() -> None:
    """Build and search a tiny in-memory fictional index."""
    sample = """## DEMO-1.1 Late delivery example
Fictional example: a parcel arrived after its estimated time.

## DEMO-1.2 Cold food example
Fictional example: food reached a customer at a low temperature.

## DEMO-1.3 Missing item example
Fictional example: an item was missing from a delivery.
"""

    query = "food arrived cold"

    print("\n=== FICTIONAL HYBRID RETRIEVAL DEMO ===")
    print("These examples are not official policies.")
    print("Loading the multilingual embedding model...")

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu",
    )

    chunks = chunk_markdown(sample, section="demo")

    # Embed clauses once when building the in-memory index.
    vectors = model.encode(
        [f"{chunk.title}. {chunk.text}" for chunk in chunks],
        normalize_embeddings=True,
    )

    retriever = HybridRetriever(chunks, vectors, alpha=0.7)

    # Embed the query separately at search time.
    query_vector = model.encode(query, normalize_embeddings=True)
    results = retriever.search(query, query_vector, k=3)

    print(f"\nQuery: {query}")
    print("Ranked fictional examples:")

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result.chunk.clause_id} | "
            f"{result.chunk.title} | score={result.score:.4f}"
        )

    print("\nDemo only: no policy decisions were made and no files were saved.")


if __name__ == "__main__":
    main()
