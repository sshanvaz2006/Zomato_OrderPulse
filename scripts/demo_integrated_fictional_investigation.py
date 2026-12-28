"""Offline fictional investigation using existing OrderPulse components."""

import asyncio
import json
from pathlib import Path

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.investigation import investigate_order
from orderpulse.agent.policy_tool import PolicySearchHandler
from orderpulse.agent.tool_schemas import ToolArguments
from orderpulse.api.feature_demo import FictionalFeatures, score_features
from orderpulse.rag.retriever import HybridRetriever
from scripts.demo_fictional_corpus import MODEL_NAME, load_fictional_artifacts

ORDER_ID = "ZMT-DEMO-20220329-000001"
QUERY = "My order arrived late. Please help."


async def run_investigation(dispatcher: ToolDispatcher) -> dict[str, object]:
    """Run a budgeted investigation; always end without an action."""
    budget = ToolBudget(max_calls=6)
    investigation = await investigate_order(ORDER_ID, dispatcher, budget)

    if investigation.status != "received":
        return {
            "status": "investigation_unavailable",
            "investigation_status": investigation.status,
            "tool_calls_used": budget.used,
            "action_executed": False,
            "ticket_created": False,
        }

    try:
        policy = await asyncio.wait_for(
            dispatcher.call(
                "search_zomato_policy_rag",
                {"query": QUERY, "k": 3, "section": "delay", "is_gold": False},
                budget,
            ),
            timeout=30.0,
        )
    except Exception:  # noqa: BLE001 - fail closed at tool boundary
        return {
            "status": "policy_unavailable",
            "tool_calls_used": budget.used,
            "action_executed": False,
            "ticket_created": False,
        }

    # Never treat a fictional or malformed result as verified policy.
    chunks = policy.get("chunks")
    if policy.get("policy_verified") is not False or not isinstance(chunks, list):
        return {
            "status": "policy_unavailable",
            "tool_calls_used": budget.used,
            "action_executed": False,
            "ticket_created": False,
        }

    assert investigation.risk is not None
    assert investigation.timeline is not None

    return {
        "status": "fictional_investigation_complete",
        "risk": investigation.risk.model_dump(mode="json"),
        "timeline": investigation.timeline.model_dump(mode="json"),
        "policy_verified": False,
        "policy_chunks": chunks,
        "tool_calls_used": budget.used,
        "action_executed": False,
        "ticket_created": False,
        "notice": (
            "Fictional demonstration only. Model calibration is inadequate, "
            "timeline is fabricated, policies are unverified, and no action "
            "is authorized."
        ),
    }


def build_dispatcher() -> ToolDispatcher:
    """Build local handlers for exactly one fabricated scenario."""
    from sentence_transformers import SentenceTransformer

    chunks, vectors = load_fictional_artifacts(Path.cwd())
    retriever = HybridRetriever(chunks, vectors, alpha=0.7)
    embedder_model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )

    class LocalEmbedder:
        """Adapt the cached sentence transformer to the policy handler."""

        def embed_query(self, query: str):
            return embedder_model.encode(
                query,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

    async def risk_handler(args: ToolArguments) -> dict[str, object]:
        if getattr(args, "order_id", None) != ORDER_ID:
            raise ValueError("Only the fictional order is supported")

        features = FictionalFeatures(
            distance_km=4.0,
            promised_eta_min=35.0,
            order_hour=19,
            day_of_week=1,
            kitchen_load_30m=1.0,
            zone_order_count_60m=4.0,
            restaurant_key="fictional_restaurant",
            zone_key="fictional_zone",
        )
        delay, score = await asyncio.to_thread(score_features, features)

        # Demonstration labels only, not validated decision thresholds.
        band = "HIGH" if score >= 0.7 else "MEDIUM" if score >= 0.3 else "LOW"

        return {
            "order_id": ORDER_ID,
            "predicted_delay_min": delay,
            "sla_breach_probability": score,
            "risk_band": band,
            "top_drivers": [],
            "model_version": "preliminary_not_promoted",
        }

    async def timeline_handler(args: ToolArguments) -> dict[str, object]:
        if getattr(args, "order_id", None) != ORDER_ID:
            raise ValueError("Only the fictional order is supported")

        return {
            "order_id": ORDER_ID,
            "order_placed_at": "2022-03-29T19:00:00+05:30",
            "accepted_at": "2022-03-29T19:05:00+05:30",
            "food_ready_at": "2022-03-29T19:20:00+05:30",
            "picked_up_at": "2022-03-29T19:25:00+05:30",
        }

    return ToolDispatcher(
        {
            "predict_order_risk": risk_handler,
            "get_order_timeline": timeline_handler,
            "search_zomato_policy_rag": PolicySearchHandler(
                retriever, LocalEmbedder()
            ),
        }
    )


def main() -> int:
    """Run the local demo, failing safely if its artifacts are unavailable."""
    print("=== FICTIONAL OFFLINE INVESTIGATION ===", flush=True)
    print("Loading local model and fictional policy components...", flush=True)

    try:
        dispatcher = build_dispatcher()
        result = asyncio.run(run_investigation(dispatcher))
    except Exception as exc:  # noqa: BLE001 - fail closed in demo
        print(f"Demo unavailable: {type(exc).__name__}: {exc}")
        print("No action or ticket was created.")
        return 1

    print(json.dumps(result, indent=2))
    print("\nRisk bands are illustrative, not validated thresholds.")
    return 0 if result["status"] == "fictional_investigation_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
