"""Recheck the fictional held-out retrieval results without modifying files."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ALPHA = 0.7


def main() -> None:
    """Recompute rankings using the frozen queries and compare saved results."""
    query_path = Path("eval_sets/rag_queries_fictional_heldout.jsonl")
    source_path = Path("data/processed/policy_clauses_fictional.jsonl")
    vector_path = Path("artifacts/index/fictional_policy_vectors.npy")
    manifest_path = Path("artifacts/index/fictional_policy_manifest.json")
    result_path = Path("eval_sets/rag_results_fictional_heldout.json")

    query_bytes = query_path.read_bytes()
    source_bytes = source_path.read_bytes()
    query_hash = hashlib.sha256(query_bytes).hexdigest()
    source_hash = hashlib.sha256(source_bytes).hexdigest()

    queries = [
        json.loads(line)
        for line in query_bytes.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    rows = [
        json.loads(line)
        for line in source_bytes.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    saved = json.loads(result_path.read_text(encoding="utf-8-sig"))

    if manifest.get("source_sha256") != source_hash:
        raise ValueError("Clause source does not match the index manifest")
    if manifest.get("policy_verified") is not False:
        raise ValueError("Index must remain fictional and unverified")
    if saved["query_sha256"] != query_hash or saved["clause_sha256"] != source_hash:
        raise ValueError("Saved results do not match current query and clause files")
    if saved["alpha_fixed_before_evaluation"] != ALPHA or saved["model_name"] != MODEL:
        raise ValueError("Saved evaluation configuration differs")
    if len(queries) != 12 or len({q["id"] for q in queries}) != 12:
        raise ValueError("Expected 12 uniquely identified queries")

    chunks = [
        PolicyChunk(
            clause_id=row["clause_id"],
            section=row["section"],
            title=row["title"],
            text=row["text"],
            max_credit_inr=row["max_credit_inr"],
        )
        for row in rows
    ]
    known = {chunk.clause_id for chunk in chunks}
    if len(chunks) != 48 or len(known) != 48:
        raise ValueError("Expected 48 unique clauses")
    if any(
        row.get("policy_verified") is not False
        or row.get("max_credit_inr") is not None
        for row in rows
    ):
        raise ValueError("All clauses must remain fictional and unverified")
    if any(
        query.get("policy_verified") is not False
        or not query.get("relevant_clause_ids")
        or not set(query["relevant_clause_ids"]).issubset(known)
        for query in queries
    ):
        raise ValueError("Invalid query labels or verification status")

    vectors = np.load(vector_path, allow_pickle=False)
    if (
        vectors.shape != (48, 384)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Invalid or unnormalised policy vectors")

    print("Loading embedding model from local cache...")
    model = SentenceTransformer(MODEL, device="cpu", local_files_only=True)
    query_vectors = np.asarray(
        model.encode(
            [query["query"] for query in queries],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    if query_vectors.shape != (12, 384) or not np.isfinite(query_vectors).all():
        raise ValueError("Invalid query embeddings")

    retriever = HybridRetriever(chunks, vectors, alpha=ALPHA)
    results = []

    for index, query in enumerate(queries):
        found = retriever.search(query["query"], query_vectors[index], k=3)
        ranked = [item.chunk.clause_id for item in found]
        relevant = set(query["relevant_clause_ids"])
        positions = [
            position
            for position, clause_id in enumerate(ranked, 1)
            if clause_id in relevant
        ]
        results.append(
            {
                "query_id": query["id"],
                "relevant_clause_ids": query["relevant_clause_ids"],
                "ranked_clause_ids": ranked,
                "hit_at_3": int(bool(positions)),
                "reciprocal_rank_at_3": 1.0 / positions[0] if positions else 0.0,
            }
        )

    hit_rate = sum(result["hit_at_3"] for result in results) / len(results)
    mrr = sum(result["reciprocal_rank_at_3"] for result in results) / len(results)

    print(f"Queries: {len(results)}")
    print(f"Assigned-clause Hit@3: {hit_rate:.4f}")
    print(f"MRR@3: {mrr:.4f}")

    if results != saved["results"]:
        raise ValueError("Recomputed per-query results differ from saved results")
    if not np.isclose(hit_rate, saved["hit_at_3"]) or not np.isclose(
        mrr, saved["mrr_at_3"]
    ):
        raise ValueError("Recomputed summary differs from saved results")

    print("Per-query results and summary match the saved results.")
    print("Fictional, small, not independently authored; not real-policy evidence.")
    print("No files were changed.")


if __name__ == "__main__":
    main()
