"""Demonstrate retrieval metrics on a tiny fictional policy corpus."""

from sentence_transformers import SentenceTransformer

from orderpulse.evaluation.rag_eval import mean_hit_at_k, mean_retrieval_metrics
from orderpulse.rag.chunker import chunk_markdown
from orderpulse.rag.retriever import HybridRetriever


def main() -> None:
    """Evaluate a few illustrative queries without saving an index."""
    sample = """## DEMO-1.1 Late delivery example
Fictional example: a delivery arrived after its estimated time.

## DEMO-1.2 Cold food example
Fictional example: food reached a customer at a low temperature.

## DEMO-1.3 Missing item example
Fictional example: an item was missing from a delivery.

## DEMO-1.4 Wrong order example
Fictional example: a customer received someone else's order.
"""

    queries = [
        ("my delivery arrived late", {"DEMO-1.1"}),
        ("my food arrived cold", {"DEMO-1.2"}),
        ("an item is missing", {"DEMO-1.3"}),
        ("I received the wrong order", {"DEMO-1.4"}),
    ]

    print("=== FICTIONAL RETRIEVAL METRIC DEMO ===")
    print("Four illustrative queries; not an official policy evaluation.")
    print("Loading the embedding model from the local cache...")

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu",
        local_files_only=True,
    )

    chunks = chunk_markdown(sample, section="demo")
    vectors = model.encode(
        [f"{chunk.title}. {chunk.text}" for chunk in chunks],
        normalize_embeddings=True,
    )
    retriever = HybridRetriever(chunks, vectors, alpha=0.7)

    cases: list[tuple[list[str], set[str]]] = []

    for query, relevant_ids in queries:
        query_vector = model.encode(query, normalize_embeddings=True)
        results = retriever.search(query, query_vector, k=3)
        retrieved_ids = [result.chunk.clause_id for result in results]
        cases.append((retrieved_ids, relevant_ids))

        print(f"\nQuery: {query}")
        print("Top three:", retrieved_ids)
        print("Expected fictional clause:", sorted(relevant_ids))

    hit_rate = mean_hit_at_k(cases, k=3)
    fractional_recall, mean_rank = mean_retrieval_metrics(cases, k=3)

    print("\n=== DEMO RESULTS ===")
    print(f"Hit@3: {hit_rate:.3f}")
    print(f"Fractional Recall@3: {fractional_recall:.3f}")
    print(f"Mean reciprocal rank: {mean_rank:.3f}")
    print("Tiny fictional example only; not evidence of PRD target achievement.")
    print("No policy decisions made and no index files saved.")


if __name__ == "__main__":
    main()
