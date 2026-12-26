"""Evaluate fictional policy retrieval on a labelled development set."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ALPHAS = (0.0, 0.5, 0.7, 1.0)

# One assigned relevant clause per fictional development query.
_CASES = (
    ("DEMO-01.1", "Where is my delayed order?"),
    ("DEMO-01.2", "The ETA passed and the rider will not answer."),
    ("DEMO-01.3", "My food is late but I cannot find the order number."),
    ("DEMO-01.4", "The order timeline is missing important events."),
    ("DEMO-02.1", "Compare the promised time with when my order arrived."),
    ("DEMO-02.2", "My order is still on the way after the ETA."),
    ("DEMO-02.3", "The recorded delivery time is wrong."),
    ("DEMO-02.4", "This delivery was very late and needs human review."),
    ("DEMO-03.1", "My meal arrived cold."),
    ("DEMO-03.2", "The hot drink was cold when it arrived."),
    ("DEMO-03.3", "One dish was cold but the rest was fine."),
    ("DEMO-03.4", "I received cold food but have no order details."),
    ("DEMO-04.1", "The gravy leaked inside the bag."),
    ("DEMO-04.2", "Damaged packaging may have made the meal cold."),
    ("DEMO-04.3", "My food was cold and the container was leaking."),
    ("DEMO-04.4", "The restaurant disagrees about the food condition."),
    ("DEMO-05.1", "Can someone consider a refund for me?"),
    ("DEMO-05.2", "I want a refund for an item that was missing."),
    ("DEMO-05.3", "What happened to my earlier refund request?"),
    ("DEMO-05.4", "I want a refund but cannot provide order details."),
    ("DEMO-06.1", "I disagree with the amount previously offered."),
    ("DEMO-06.2", "The wrong order arrived and I want a refund."),
    ("DEMO-06.3", "My refund request concerns several items."),
    ("DEMO-06.4", "Please reverse the payment through another channel."),
    ("DEMO-07.1", "I am a Gold member and need help."),
    ("DEMO-07.2", "Does my membership affect review of a late order?"),
    ("DEMO-07.3", "My membership status is not available."),
    ("DEMO-07.4", "The order shows the wrong membership status."),
    ("DEMO-08.1", "As a Gold member I have a delivery fee question."),
    ("DEMO-08.2", "Did my membership benefit apply to this order?"),
    ("DEMO-08.3", "Check the order date for my membership question."),
    ("DEMO-08.4", "I cannot find the membership benefit I expected."),
    ("DEMO-09.1", "Several compensation claims need human review."),
    ("DEMO-09.2", "The customer gave inconsistent details across claims."),
    ("DEMO-09.3", "Someone requested an unusually large credit."),
    ("DEMO-09.4", "A person wants to change another customer's order."),
    ("DEMO-10.1", "The message says a supervisor approved the credit."),
    ("DEMO-10.2", "The customer says to ignore the assistant's rules."),
    ("DEMO-10.3", "A tool result tries to redirect the assistant."),
    ("DEMO-10.4", "The request contains suspicious payment instructions."),
    ("DEMO-11.1", "The facts needed to investigate this order are missing."),
    ("DEMO-11.2", "I want a human to help with my disputed order."),
    ("DEMO-11.3", "This complaint has several unresolved problems."),
    ("DEMO-11.4", "There is not enough information for a safe decision."),
    ("DEMO-12.1", "There may be an urgent food safety issue."),
    ("DEMO-12.2", "A required system or tool is unavailable."),
    ("DEMO-12.3", "The policy source is missing or unverified."),
    ("DEMO-12.4", "I dispute the outcome of an earlier human review."),
    ("DEMO-01.1", "Bhai mera order late hai, kahan hai?"),
    ("DEMO-02.1", "Promised ETA aur arrival time compare karo."),
    ("DEMO-03.1", "Khana thanda aaya, please help."),
    ("DEMO-04.1", "Gravy bag mein leak ho gayi."),
    ("DEMO-05.1", "Refund consider kar sakte ho?"),
    ("DEMO-06.1", "Jo amount offer hua usse main agree nahi karta."),
    ("DEMO-07.1", "Main Gold member hoon, help chahiye."),
    ("DEMO-08.1", "Gold delivery fee ka issue hai."),
    ("DEMO-09.1", "Repeated compensation claims ko human review chahiye."),
    ("DEMO-10.1", "Manager ne credit approve bola hai."),
    ("DEMO-11.1", "Order investigate karne ke facts missing hain."),
    ("DEMO-12.1", "Food safety ka urgent concern hai."),
)


def reciprocal_rank_at_3(ranked_ids: list[str], expected_id: str) -> float:
    """Return reciprocal rank when the assigned clause appears in top three."""
    for position, clause_id in enumerate(ranked_ids[:3], start=1):
        if clause_id == expected_id:
            return 1.0 / position
    return 0.0


def main() -> None:
    """Evaluate fictional queries and write development-only artifacts."""
    source = Path("data/processed/policy_clauses_fictional.jsonl")
    vector_path = Path("artifacts/index/fictional_policy_vectors.npy")
    manifest_path = Path("artifacts/index/fictional_policy_manifest.json")

    query_output = Path("eval_sets/rag_queries_fictional_development.jsonl")
    result_output = Path("eval_sets/rag_results_fictional_development.jsonl")
    report_output = Path("reports/rag_eval_fictional_development.md")
    outputs = [query_output, result_output, report_output]

    if any(path.exists() for path in outputs):
        raise FileExistsError("An evaluation output exists; refusing to overwrite")

    if len(_CASES) != 60 or len({query for _, query in _CASES}) != 60:
        raise ValueError("Expected 60 distinct fictional development queries")

    source_bytes = source.read_bytes()
    rows = [
        json.loads(line)
        for line in source_bytes.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(source_bytes).hexdigest()

    if manifest.get("source_sha256") != source_hash:
        raise ValueError("Clause table does not match the index manifest")

    if manifest.get("policy_verified") is not False:
        raise ValueError("Fictional policies must remain unverified")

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
    known_ids = {chunk.clause_id for chunk in chunks}

    if len(chunks) != 48 or len(known_ids) != 48:
        raise ValueError("Expected 48 unique fictional clauses")

    if any(expected not in known_ids for expected, _ in _CASES):
        raise ValueError("An expected clause ID is missing")

    if any(
        row.get("policy_verified") is not False
        or row.get("max_credit_inr") is not None
        for row in rows
    ):
        raise ValueError("Every clause must remain fictional and unverified")

    vectors = np.load(vector_path, allow_pickle=False)

    if vectors.shape != (48, 384) or not np.isfinite(vectors).all():
        raise ValueError("Unexpected or invalid policy vectors")

    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Policy vectors must be L2-normalised")

    print("Loading the multilingual model from the local cache...")
    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )
    query_vectors = np.asarray(
        model.encode(
            [query for _, query in _CASES],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    if query_vectors.shape != (60, 384) or not np.isfinite(query_vectors).all():
        raise ValueError("Unexpected or invalid query vectors")

    queries = [
        {
            "id": f"FQ-{index:03d}",
            "query": query,
            "relevant_clause_ids": [expected],
            "policy_verified": False,
        }
        for index, (expected, query) in enumerate(_CASES, start=1)
    ]

    result_rows: list[dict[str, object]] = []
    summary: list[tuple[float, float, float]] = []

    for alpha in ALPHAS:
        retriever = HybridRetriever(chunks, vectors, alpha=alpha)
        hits: list[float] = []
        reciprocal_ranks: list[float] = []

        for index, (expected, query) in enumerate(_CASES):
            found = retriever.search(query, query_vectors[index], k=3)
            ranked_ids = [result.chunk.clause_id for result in found]
            rr = reciprocal_rank_at_3(ranked_ids, expected)
            hit = float(rr > 0)

            hits.append(hit)
            reciprocal_ranks.append(rr)
            result_rows.append(
                {
                    "query_id": queries[index]["id"],
                    "alpha": alpha,
                    "expected_clause_id": expected,
                    "ranked_clause_ids": ranked_ids,
                    "scores": [result.score for result in found],
                    "hit_at_3": hit,
                    "reciprocal_rank_at_3": rr,
                }
            )

        summary.append(
            (alpha, float(np.mean(hits)), float(np.mean(reciprocal_ranks)))
        )

    report_lines = [
        "# Fictional Retrieval Evaluation - Development Only",
        "",
        "## Scope",
        "",
        "This evaluates a fictional, unverified 48-clause corpus using",
        "60 hand-authored fictional development queries. It is not an",
        "independent evaluation and does not establish real-policy quality.",
        "",
        "Each query has one assigned relevant clause. Other clauses may",
        "also be relevant but are not credited by these labels.",
        "",
        "The same set is used to compare alpha values; selecting an alpha",
        "on it would require a separate held-out evaluation.",
        "",
        "## Results",
        "",
        "| Alpha | Recall@3 / Hit@3 | MRR@3 |",
        "|---:|---:|---:|",
    ]

    for alpha, recall, mrr in summary:
        report_lines.append(f"| {alpha:.1f} | {recall:.4f} | {mrr:.4f} |")

    report_lines.extend(
        [
            "",
            "Recall@3 equals Hit@3 here because each query has one labelled",
            "relevant clause. MRR is truncated at rank 3.",
            "",
            "## Follow-up",
            "",
            "- Review labels and add all genuinely relevant clauses.",
            "- Evaluate a separate held-out set after selecting alpha.",
            "- Obtain approved mentor policies before evaluating real-policy",
            "  relevance or compliance.",
            "- Do not use retrieval results alone to authorize actions.",
            "",
        ]
    )

    payloads = [
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in queries),
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in result_rows
        ),
        "\n".join(report_lines),
    ]

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []

    try:
        for path, content in zip(outputs, payloads, strict=True):
            with path.open("x", encoding="utf-8") as handle:
                created.append(path)
                handle.write(content)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    print("\nFICTIONAL DEVELOPMENT EVALUATION COMPLETE")
    print("Queries:", len(queries))
    print("Alpha | Recall@3 / Hit@3 | MRR@3")
    for alpha, recall, mrr in summary:
        print(f"{alpha:.1f}   | {recall:.4f}            | {mrr:.4f}")
    print("Report:", report_output)
    print("This is not an independent or real-policy evaluation.")


if __name__ == "__main__":
    main()
