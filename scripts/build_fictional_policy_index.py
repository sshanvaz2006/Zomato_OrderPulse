"""Build offline embeddings and an index for fictional policy clauses."""

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSION = 384


def main() -> None:
    """Build and verify fictional artifacts without overwriting existing files."""
    source = Path("data/processed/policy_clauses_fictional.jsonl")
    table_path = Path("data/processed/policy_clauses_fictional_embedded.parquet")
    vector_path = Path("artifacts/index/fictional_policy_vectors.npy")
    index_path = Path("artifacts/index/fictional_policy.faiss")
    manifest_path = Path("artifacts/index/fictional_policy_manifest.json")
    outputs = [table_path, vector_path, index_path, manifest_path]

    if not source.is_file():
        raise FileNotFoundError("Fictional clause table not found")

    if any(path.exists() for path in outputs):
        raise FileExistsError("An output already exists; refusing to overwrite")

    source_bytes = source.read_bytes()
    rows = [
        json.loads(line)
        for line in source_bytes.decode("utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(rows) != 48:
        raise ValueError("Expected 48 fictional clauses")

    ids = [row["clause_id"] for row in rows]

    if len(set(ids)) != len(ids):
        raise ValueError("Fictional clause IDs must be unique")

    if any(
        row.get("policy_verified") is not False
        or row.get("max_credit_inr") is not None
        for row in rows
    ):
        raise ValueError("Every fictional clause must be unverified with no cap")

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
    texts = [f"{chunk.title}. {chunk.text}" for chunk in chunks]

    print("Loading the multilingual model from the local cache...")
    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )
    vectors = np.ascontiguousarray(
        model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    if vectors.shape != (len(chunks), DIMENSION):
        raise ValueError(f"Unexpected embedding shape: {vectors.shape}")

    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be finite")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings must be L2-normalised")

    # Verify compatibility with the existing hybrid retriever.
    retriever = HybridRetriever(chunks, vectors, alpha=0.7)
    query = "My order arrived late. Please help."
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    demo_results = retriever.search(query, query_vector, k=3)

    if len(demo_results) != 3:
        raise ValueError("Expected three fictional retrieval results")

    # Save an exact cosine FAISS index in the same insertion order.
    index = faiss.IndexFlatIP(DIMENSION)
    index.add(vectors)
    index_bytes = faiss.serialize_index(index).tobytes()

    table = pd.DataFrame(rows)
    table["embedding"] = vectors.tolist()

    manifest = {
        "description": "Fictional development corpus; not official policy",
        "policy_verified": False,
        "model": MODEL_NAME,
        "embedding_dimension": DIMENSION,
        "clause_count": len(chunks),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "vector_order": "Same order as the source JSONL clause rows",
        "bm25": "Rebuilt from chunks by HybridRetriever",
    }

    table_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    try:
        with table_path.open("xb") as handle:
            created.append(table_path)
            table.to_parquet(handle, index=False)

        with vector_path.open("xb") as handle:
            created.append(vector_path)
            np.save(handle, vectors, allow_pickle=False)

        with index_path.open("xb") as handle:
            created.append(index_path)
            handle.write(index_bytes)

        with manifest_path.open("x", encoding="utf-8") as handle:
            created.append(manifest_path)
            json.dump(manifest, handle, indent=2)
            handle.write("\n")

        # Read back all numeric artifacts before declaring success.
        saved_vectors = np.load(vector_path, allow_pickle=False)
        np.testing.assert_array_equal(saved_vectors, vectors)

        saved_index = faiss.read_index(str(index_path))
        if saved_index.ntotal != len(chunks) or saved_index.d != DIMENSION:
            raise ValueError("Saved FAISS index has unexpected dimensions")

        saved_table = pd.read_parquet(table_path)
        if len(saved_table) != len(chunks):
            raise ValueError("Saved clause table has an unexpected row count")

        saved_embeddings = np.stack(saved_table["embedding"].to_numpy())
        np.testing.assert_allclose(saved_embeddings, vectors, atol=1e-6)

    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    print("\nFICTIONAL INDEX BUILD PASSED")
    print("Clauses:", len(chunks))
    print("Embedding shape:", vectors.shape)
    print("FAISS vectors:", saved_index.ntotal)
    print("Embedded table:", table_path)
    print("Vectors:", vector_path)
    print("FAISS index:", index_path)
    print("Manifest:", manifest_path)
    print("Demo query:", query)
    for result in demo_results:
        print(f"  {result.chunk.clause_id}: {result.score:.4f}")
    print("All policies remain fictional and unverified.")
    print("The demo ranking is not a formal retrieval evaluation.")


if __name__ == "__main__":
    main()
