"""Parse the PRD's sample Markdown clause format."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyChunk:
    """One parsed clause and its source metadata."""

    clause_id: str
    section: str
    title: str
    text: str
    max_credit_inr: float | None


def chunk_markdown(markdown: str, section: str) -> list[PolicyChunk]:
    """Parse clauses headed by '## CLAUSE-ID Title'.

    This is a preliminary parser for the PRD's sample format. A cap
    extracted here must not independently authorise a payment or credit.
    """
    if not section.strip():
        raise ValueError("Section must not be empty")

    heading_pattern = re.compile(r"^##[ \t]+([^\r\n]+)", re.MULTILINE)
    headings = list(heading_pattern.finditer(markdown))

    if not headings:
        raise ValueError("No clause headings found")

    chunks: list[PolicyChunk] = []
    seen_ids: set[str] = set()

    for index, heading in enumerate(headings):
        heading_text = heading.group(1).strip()

        # Examples: CX-REF-2.3, GOLD-1.4, FRAUD-3.1.
        parsed = re.fullmatch(
            r"([A-Z0-9]+(?:-[A-Z0-9]+)*-\d+(?:\.\d+)*)[ \t]+(.+)",
            heading_text,
        )

        if parsed is None:
            raise ValueError(f"Unsupported clause heading: {heading_text}")

        clause_id, title = parsed.groups()

        if clause_id in seen_ids:
            raise ValueError(f"Duplicate clause ID: {clause_id}")

        seen_ids.add(clause_id)

        end = headings[index + 1].start() if index + 1 < len(headings) else len(markdown)
        body = markdown[heading.end() : end].strip()

        if not body:
            raise ValueError(f"Empty clause: {clause_id}")

        # Only accept an explicitly written numeric cap.
        cap_lines = [
            line.strip() for line in body.splitlines() if line.strip().startswith("max_credit_inr:")
        ]

        if len(cap_lines) > 1:
            raise ValueError(f"Multiple caps in clause: {clause_id}")

        cap: float | None = None

        if cap_lines:
            cap_match = re.fullmatch(
                r"max_credit_inr:[ \t]*(\d+(?:\.\d+)?)",
                cap_lines[0],
            )
            if cap_match is None:
                raise ValueError(f"Invalid cap in clause: {clause_id}")
            cap = float(cap_match.group(1))

        chunks.append(
            PolicyChunk(
                clause_id=clause_id,
                section=section.strip(),
                title=title.strip(),
                text=body,
                max_credit_inr=cap,
            )
        )

    return chunks
