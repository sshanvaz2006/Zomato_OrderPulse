"""Tests for the preliminary sample-format policy chunker."""

import pytest

from orderpulse.rag.chunker import chunk_markdown


def test_parses_two_fictional_clauses() -> None:
    sample = """## DEMO-1.1 First example
Fictional example text.
max_credit_inr: 25

## DEMO-1.2 Second example
Another fictional example.
"""

    chunks = chunk_markdown(sample, section="demo")

    assert len(chunks) == 2
    assert chunks[0].clause_id == "DEMO-1.1"
    assert chunks[0].section == "demo"
    assert chunks[0].max_credit_inr == 25.0
    assert chunks[1].max_credit_inr is None


def test_rejects_duplicate_ids() -> None:
    sample = """## DEMO-1.1 First
Text one.
## DEMO-1.1 Second
Text two.
"""

    with pytest.raises(ValueError, match="Duplicate"):
        chunk_markdown(sample, section="demo")


def test_rejects_invalid_cap() -> None:
    sample = """## DEMO-1.1 Example
Text.
max_credit_inr: unknown
"""

    with pytest.raises(ValueError, match="Invalid cap"):
        chunk_markdown(sample, section="demo")


def test_rejects_missing_heading() -> None:
    with pytest.raises(ValueError, match="No clause headings"):
        chunk_markdown("Example text", section="demo")
