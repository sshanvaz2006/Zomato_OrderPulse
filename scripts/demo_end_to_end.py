"""Offline end-to-end demonstration using fictional components."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.durable_ledger import DurableSimulationLedger
from orderpulse.agent.investigation import investigate_order
from orderpulse.agent.policy_tool import PolicySearchHandler
from orderpulse.agent.tool_schemas import ToolArguments
from orderpulse.agent.workflow import screen_proposal
from orderpulse.rag.chunker import PolicyChunk
from orderpulse.rag.retriever import HybridRetriever


ORDER_ID = "ZMT-BLR-20240712-884213"


class FictionalEmbedder:
    """Provide a small deterministic vector for the offline demo."""

    def embed_query(self, query: str) -> list[float]:
        return [0.0, 1.0]


async def fictional_risk(args: ToolArguments) -> dict[str, object]:
    """Return a fictional risk shape, not a real prediction."""
    return {
        "order_id": ORDER_ID,
        "predicted_delay_min": 3.0,
        "sla_breach_probability": 0.2,
        "risk_band": "LOW",
        "top_drivers": ["fictional example"],
        "model_version": "fictional-fixture-not-calibrated",
    }


async def fictional_timeline(args: ToolArguments) -> dict[str, object]:
    """Return fictional timestamps, not data from a real order."""
    return {
        "order_id": ORDER_ID,
        "order_placed_at": "2024-07-12T20:41:00+05:30",
        "picked_up_at": "2024-07-12T20:50:00+05:30",
    }


async def main() -> None:
    """Demonstrate a safe fallback without real policies or actions."""
    print("\n=== OFFLINE FICTIONAL END-TO-END DEMO ===")
    print("No real customer, model prediction or official policy is used.")

    chunks = [
        PolicyChunk(
            "DEMO-1.1",
            "demo",
            "Late example",
            "Fictional example about a late delivery.",
            None,
        ),
        PolicyChunk(
            "DEMO-1.2",
            "demo",
            "Cold food example",
            "Fictional example about food arriving cold.",
            None,
        ),
        PolicyChunk(
            "DEMO-1.3",
            "demo",
            "Missing item example",
            "Fictional example about a missing item.",
            None,
        ),
    ]

    retriever = HybridRetriever(
        chunks,
        [[1, 0], [0, 1], [-1, 0]],
        alpha=0.7,
    )

    policy_handler = PolicySearchHandler(retriever, FictionalEmbedder())

    dispatcher = ToolDispatcher(
        {
            "predict_order_risk": fictional_risk,
            "get_order_timeline": fictional_timeline,
            "search_zomato_policy_rag": policy_handler,
        }
    )
    budget = ToolBudget()

    investigation = await investigate_order(ORDER_ID, dispatcher, budget)

    if investigation.status != "received":
        raise RuntimeError("Fictional investigation did not complete")

    policy_result = await dispatcher.call(
        "search_zomato_policy_rag",
        {"query": "food arrived cold", "k": 3},
        budget,
    )

    if policy_result.get("policy_verified") is not False:
        raise RuntimeError("Fictional policies must remain unverified")

    returned_chunks = policy_result.get("chunks")

    if not isinstance(returned_chunks, list):
        raise ValueError("Unexpected fictional retrieval result")

    retrieved_ids: set[str] = set()

    for chunk in returned_chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Unexpected fictional clause")

        clause_id = chunk.get("clause_id")

        if not isinstance(clause_id, str):
            raise ValueError("Fictional clause is missing an ID")

        retrieved_ids.add(clause_id)

    with TemporaryDirectory() as temporary_directory:
        database = Path(temporary_directory) / "simulation.sqlite3"
        ledger = DurableSimulationLedger(database)

        result = screen_proposal(
            request_id="fictional-demo-request",
            model_response=None,
            retrieved_clause_ids=retrieved_ids,
            policies_verified=False,
            ledger=ledger,
        )

        if result.fallback is None or result.simulation_id is None:
            raise RuntimeError("Expected a recorded fictional fallback")

        reopened_records = DurableSimulationLedger(database).entries()
        persisted = (
            len(reopened_records) == 1
            and reopened_records[0].simulation_id == result.simulation_id
        )

        print(f"Investigation status: {investigation.status}")
        print(f"Policy verified: {policy_result['policy_verified']}")
        print(f"Tool calls used: {budget.used}")
        print(f"Fallback reason: {result.fallback.reason}")
        print(f"Fallback credit: {result.fallback.credit_inr}")
        print(f"Simulated audit survives reopening: {persisted}")

    print("No real credit, notification or support ticket was created.")
    print("Temporary simulation data was removed.")


if __name__ == "__main__":
    asyncio.run(main())
