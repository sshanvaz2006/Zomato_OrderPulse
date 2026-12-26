"""Tests for the fictional development-policy corpus."""

from orderpulse.rag.chunker import chunk_markdown
from scripts.build_fictional_policy_corpus import build_documents


def test_document_and_clause_counts() -> None:
    documents = build_documents()

    assert len(documents) == 12
    assert len({filename for filename, _, _ in documents}) == 12

    chunks = [
        chunk
        for _, section, markdown in documents
        for chunk in chunk_markdown(markdown, section)
    ]

    assert len(chunks) == 48
    assert len({chunk.clause_id for chunk in chunks}) == 48


def test_all_clauses_are_fictional_and_have_no_credit_cap() -> None:
    documents = build_documents()

    for _, section, markdown in documents:
        assert "NOT AN OFFICIAL POLICY" in markdown

        for chunk in chunk_markdown(markdown, section):
            assert "Fictional exercise" in chunk.text
            assert "no credit is authorised" in chunk.text
            assert chunk.max_credit_inr is None


def test_document_build_is_reproducible() -> None:
    assert build_documents() == build_documents()
