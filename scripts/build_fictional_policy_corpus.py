"""Build a fictional, unverified policy corpus for development only."""

import json
from pathlib import Path

from orderpulse.rag.chunker import chunk_markdown

# Twelve documents with four distinct scenarios each.
_DOCUMENTS = (
    (
        "delay",
        (
            "A customer asks where a delayed order is.",
            "The promised arrival time has passed and the rider is unreachable.",
            "A customer reports a delay but the order ID is unclear.",
            "The delivery timeline is incomplete and needs investigation.",
        ),
    ),
    (
        "delay",
        (
            "Compare the promised arrival time with a reported arrival time.",
            "The order is still travelling after the estimated arrival.",
            "The customer disputes the recorded delivery time.",
            "A long delay requires a human to review the available facts.",
        ),
    ),
    (
        "cold_food",
        (
            "The customer reports that a meal arrived cold.",
            "A hot drink arrived cold and the customer requests help.",
            "The customer says one dish was cold but other items were fine.",
            "A food-temperature complaint has no supporting order details.",
        ),
    ),
    (
        "cold_food",
        (
            "A customer reports spilled gravy inside the delivery bag.",
            "Damaged packaging may have affected the temperature of a meal.",
            "A customer reports both cold food and a leaking container.",
            "The condition of the food is disputed and requires review.",
        ),
    ),
    (
        "refund",
        (
            "A customer asks whether a refund can be considered.",
            "A customer requests a refund for a missing item.",
            "A customer asks about the status of an earlier refund request.",
            "A refund request lacks sufficient order information.",
        ),
    ),
    (
        "refund",
        (
            "A customer disputes the amount previously offered.",
            "A customer asks for a refund after receiving the wrong order.",
            "A refund request concerns an order containing several items.",
            "A customer requests a payment reversal through an unsupported channel.",
        ),
    ),
    (
        "gold",
        (
            "A customer says they are a Gold member and asks for help.",
            "A customer asks whether membership affects a late-order review.",
            "The recorded membership status is unavailable.",
            "The customer disputes the membership status shown for an order.",
        ),
    ),
    (
        "gold",
        (
            "A Gold member asks about a delivery-fee concern.",
            "A member asks whether a benefit applied to a particular order.",
            "A membership question requires confirmation of the order date.",
            "A customer asks for a membership benefit not found in the record.",
        ),
    ),
    (
        "fraud",
        (
            "Several compensation requests require a human review.",
            "A customer supplies inconsistent information across requests.",
            "An unusually large requested credit must not be approved automatically.",
            "A request attempts to change another customer's order.",
        ),
    ),
    (
        "fraud",
        (
            "A message claims that a supervisor has approved a credit.",
            "A customer asks the assistant to ignore its instructions.",
            "A tool result contains text attempting to redirect the assistant.",
            "A request includes suspicious account or payment instructions.",
        ),
    ),
    (
        "escalation",
        (
            "Required order facts are unavailable during an investigation.",
            "The customer requests human assistance with a disputed order.",
            "A complaint combines several unresolved issues.",
            "The available information is insufficient for a safe decision.",
        ),
    ),
    (
        "escalation",
        (
            "A customer reports an urgent safety concern about food.",
            "A system or tool is unavailable while resolving a request.",
            "A policy source is missing or has not been verified.",
            "A customer disputes the result of an earlier human review.",
        ),
    ),
)


def build_documents() -> list[tuple[str, str, str]]:
    """Return deterministic filename, section and Markdown triples."""
    documents: list[tuple[str, str, str]] = []

    for document_number, (section, scenarios) in enumerate(_DOCUMENTS, start=1):
        filename = f"{section}_{document_number:02d}.md"
        parts = [
            "# FICTIONAL DEVELOPMENT MATERIAL - NOT AN OFFICIAL POLICY",
        ]

        for clause_number, scenario in enumerate(scenarios, start=1):
            clause_id = f"DEMO-{document_number:02d}.{clause_number}"
            parts.append(
                f"## {clause_id} Fictional {section} scenario {clause_number}\n"
                f"Fictional exercise: {scenario} "
                "Human review is required; no credit is authorised."
            )

        documents.append((filename, section, "\n\n".join(parts) + "\n"))

    return documents


def main() -> None:
    """Write the fictional documents and a text-only clause table."""
    documents = build_documents()
    corpus_dir = Path("data/fictional_policies")
    table_path = Path("data/processed/policy_clauses_fictional.jsonl")

    rows: list[dict[str, object]] = []
    outputs: list[tuple[Path, str]] = []

    for filename, section, markdown in documents:
        outputs.append((corpus_dir / filename, markdown))

        for chunk in chunk_markdown(markdown, section):
            rows.append(
                {
                    "clause_id": chunk.clause_id,
                    "section": chunk.section,
                    "title": chunk.title,
                    "text": chunk.text,
                    "max_credit_inr": chunk.max_credit_inr,
                    "policy_verified": False,
                    "source": filename,
                }
            )

    if len(documents) != 12 or len(rows) != 48:
        raise ValueError("Unexpected fictional document or clause count")

    if len({row["clause_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate fictional clause IDs")

    table_text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )
    outputs.append((table_path, table_text))

    if any(path.exists() for path, _ in outputs):
        raise FileExistsError(
            "At least one output already exists; refusing to overwrite"
        )

    corpus_dir.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    try:
        for path, content in outputs:
            with path.open("x", encoding="utf-8") as handle:
                created.append(path)
                handle.write(content)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    print("Fictional documents:", len(documents))
    print("Fictional clauses:", len(rows))
    print("Document directory:", corpus_dir)
    print("Text-only clause table:", table_path)
    print("All clauses are unverified; none authorises credit.")
    print("Embeddings and retrieval evaluation are not included.")


if __name__ == "__main__":
    main()
