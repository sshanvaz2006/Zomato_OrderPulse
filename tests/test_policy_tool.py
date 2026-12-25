"""Tests for the preliminary policy-search tool handler."""

import pytest

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher, ToolUnavailableError
from orderpulse.agent.policy_tool import PolicySearchHandler
from orderpulse.agent.tool_schemas import PredictOrderRiskArgs, SearchPolicyArgs
from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever


class FakeEmbedder:
    """Return a deterministic fictional query vector."""

    def embed_query(self, query: str) -> list[float]:
        return [0.0, 1.0]


def make_handler() -> PolicySearchHandler:
    """Build a handler using fictional clauses and vectors."""
    chunks = [
        PolicyChunk("DEMO-1.1", "delay", "Late", "Fictional late example.", None),
        PolicyChunk("DEMO-1.2", "cold_food", "Cold", "Fictional cold example.", None),
        PolicyChunk("DEMO-1.3", "refund", "Other", "Fictional other example.", None),
    ]

    retriever = HybridRetriever(
        chunks,
        [[1, 0], [0, 1], [-1, 0]],
        alpha=1.0,
    )

    return PolicySearchHandler(retriever, FakeEmbedder())


@pytest.mark.asyncio
async def test_returns_ranked_unverified_results() -> None:
    handler = make_handler()

    result = await handler(SearchPolicyArgs(query="cold food", k=2))

    assert result["policy_verified"] is False
    chunks = result["chunks"]
    assert isinstance(chunks, list)
    assert len(chunks) == 2
    assert chunks[0]["clause_id"] == "DEMO-1.2"


@pytest.mark.asyncio
async def test_respects_section_filter() -> None:
    handler = make_handler()

    result = await handler(SearchPolicyArgs(query="example", section="delay"))

    chunks = result["chunks"]
    assert isinstance(chunks, list)
    assert len(chunks) == 1
    assert chunks[0]["clause_id"] == "DEMO-1.1"


@pytest.mark.asyncio
async def test_gold_specific_search_is_unavailable() -> None:
    handler = make_handler()

    with pytest.raises(ToolUnavailableError, match="Gold"):
        await handler(SearchPolicyArgs(query="example", is_gold=True))


@pytest.mark.asyncio
async def test_rejects_wrong_argument_type() -> None:
    handler = make_handler()

    with pytest.raises(TypeError, match="SearchPolicyArgs"):
        await handler(PredictOrderRiskArgs(order_id="ZMT-BLR-20240712-884213"))


@pytest.mark.asyncio
async def test_dispatcher_uses_shared_budget() -> None:
    handler = make_handler()
    dispatcher = ToolDispatcher({"search_zomato_policy_rag": handler})
    budget = ToolBudget()

    result = await dispatcher.call(
        "search_zomato_policy_rag",
        {"query": "cold food", "k": 1},
        budget,
    )

    assert result["policy_verified"] is False
    assert budget.used == 1
