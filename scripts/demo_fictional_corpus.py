"""Search the bundled fictional policy corpus without taking actions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_fictional_artifacts(
    root: Path,
) -> tuple[list[PolicyChunk], npt.NDArray[np.float32]]:
    """Load and check the bundled fictional clauses and aligned vectors.

    These checks establish file consistency, not policy authenticity.
    """
    source = root / "data/processed/policy_clauses_fictional.jsonl"
    table_path = root / "data/processed/policy_clauses_fictional_embedded.parquet"
    vector_path = root / "artifacts/index/fictional_policy_vectors.npy"
    manifest_path = root / "artifacts/index/fictional_policy_manifest.json"

    source_bytes = source.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("policy_verified") is not False:
        raise ValueError("Fictional policy manifest must remain unverified")

    if manifest.get("source_sha256") != hashlib.sha256(source_bytes).hexdigest():
        raise ValueError("Clause table does not match its manifest")

    rows = [
        json.loads(line)
        for line in source_bytes.decode("utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(rows) != 48 or len({row["clause_id"] for row in rows}) != 48:
        raise ValueError("Expected 48 unique fictional clauses")

    if any(
        row.get("policy_verified") is not False
        or row.get("max_credit_inr") is not None
        for row in rows
    ):
        raise ValueError("Every clause must be unverified with no credit cap")

    vectors = np.asarray(
        np.load(vector_path, allow_pickle=False),
        dtype=np.float32,
    )

    if vectors.shape != (48, 384) or not np.isfinite(vectors).all():
        raise ValueError("Unexpected fictional embedding matrix")

    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Fictional embeddings must be L2-normalised")

    table = pd.read_parquet(table_path)

    if table["clause_id"].tolist() != [row["clause_id"] for row in rows]:
        raise ValueError("Embedded table clause order does not match")

    if table["text"].tolist() != [row["text"] for row in rows]:
        raise ValueError("Embedded table text does not match")

    if not table["policy_verified"].eq(False).all():
        raise ValueError("Embedded clauses must remain unverified")

    if not table["max_credit_inr"].isna().all():
        raise ValueError("Fictional clauses must not contain credit caps")

    table_vectors = np.stack(table["embedding"].to_numpy())

    if not np.allclose(table_vectors, vectors, atol=1e-6):
        raise ValueError("Embedded table vectors do not match saved vectors")

    chunks = [
        PolicyChunk(
            clause_id=row["clause_id"],
            section=row["section"],
            title=row["title"],
            text=row["text"],
            max_credit_inr=None,
        )
        for row in rows
    ]
    return chunks, vectors


def main() -> None:
    """Run one local fictional retrieval query."""
    parser = argparse.ArgumentParser(
        description="Search fictional, unverified OrderPulse clauses."
    )
    parser.add_argument(
        "--query",
        default="My order arrived late. Please help.",
        help="Fictional query, maximum 300 characters.",
    )
    args = parser.parse_args()
    query: str = args.query.strip()

    if not query or len(query) > 300:
        parser.error("query must contain 1 to 300 non-whitespace characters")

    chunks, vectors = load_fictional_artifacts(Path.cwd())

    # Import only when the interactive demo runs, not when tests collect.
    from sentence_transformers import SentenceTransformer

    print("Loading the multilingual model from the local cache...")
    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # HybridRetriever rebuilds its vector and BM25 indices in memory.
    retriever = HybridRetriever(chunks, vectors, alpha=0.7)
    results = retriever.search(query, query_vector, k=3)

    print("\n=== FICTIONAL POLICY RETRIEVAL DEMO ===")
    print("Policies are unverified; no credit or action is authorized.")
    print("Query:", query)

    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result.chunk.clause_id} | "
            f"{result.chunk.section} | score={result.score:.4f}"
        )
        print(result.chunk.text)

    print("\nDevelopment demo only; rankings can be incorrect.")
    print("No external model service or action tool was called.")


if __name__ == "__main__":
    main()
