"""Offline scripted tool-loop demonstration; no LLM or real action."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.durable_ledger import DurableSimulationLedger
from orderpulse.agent.model_loop import ModelStep, ToolExchange, run_model_loop
from orderpulse.agent.workflow import screen_proposal
from scripts.demo_integrated_fictional_investigation import (
    ORDER_ID,
    QUERY,
    build_dispatcher,
)


class ScriptedClient:
    """Request a fixed sequence of tools; this is not a language model."""

    async def next_step(
        self,
        order_id: str,
        customer_message: str,
        history: tuple[ToolExchange, ...],
    ) -> ModelStep:
        expected = (
            "predict_order_risk",
            "get_order_timeline",
            "search_zomato_policy_rag",
        )

        if tuple(item.tool_name for item in history) != expected[: len(history)]:
            raise ValueError("Unexpected scripted history")

        if len(history) == 0:
            return ModelStep(
                kind="tool",
                call_id="risk",
                tool_name=expected[0],
                tool_arguments={"order_id": order_id},
            )

        if len(history) == 1:
            return ModelStep(
                kind="tool",
                call_id="timeline",
                tool_name=expected[1],
                tool_arguments={"order_id": order_id},
            )

        if len(history) == 2:
            return ModelStep(
                kind="tool",
                call_id="policy",
                tool_name=expected[2],
                tool_arguments={
                    "query": QUERY,
                    "k": 3,
                    "section": "delay",
                    "is_gold": False,
                },
            )

        if len(history) == 3:
            policy = json.loads(history[2].result_json)
            if not isinstance(policy, dict) or policy.get("policy_verified") is not False:
                raise ValueError("Fictional policy must remain unverified")

            return ModelStep(
                kind="final",
                final_text='{"decision":"ESCALATE"}',
            )

        raise ValueError("Unexpected number of tool calls")


async def run_scripted_demo(
    dispatcher: ToolDispatcher,
    ledger: DurableSimulationLedger,
) -> dict[str, object]:
    """Run a scripted loop, then screen it against unverified policy."""
    result = await run_model_loop(
        order_id=ORDER_ID,
        customer_message=QUERY,
        client=ScriptedClient(),
        dispatcher=dispatcher,
        timeout_seconds=60.0,
    )

    if result.status != "PROPOSAL":
        return {
            "status": "loop_unavailable",
            "reason": result.reason,
            "tool_calls": result.tool_calls,
            "action_executed": False,
            "ticket_created": False,
        }

    screened = screen_proposal(
        request_id="scripted-fictional-demo",
        model_response=result.proposal,
        retrieved_clause_ids=set(),
        policies_verified=False,
        ledger=ledger,
    )

    if screened.fallback is None or screened.simulation_id is None:
        raise RuntimeError("Expected a recorded safe fallback")

    return {
        "status": "fictional_fallback_recorded",
        "client_type": "fixed_script_not_llm",
        "tool_calls": result.tool_calls,
        "fallback_reason": screened.fallback.reason,
        "credit_inr": screened.fallback.credit_inr,
        "simulation_id": screened.simulation_id,
        "action_executed": False,
        "ticket_created": False,
        "notice": (
            "Fictional development demonstration. The model is preliminary, "
            "the timeline is fabricated, and policies are unverified."
        ),
    }


def main() -> int:
    """Run with local artifacts and a temporary simulated ledger."""
    print("=== OFFLINE SCRIPTED TOOL-LOOP DEMO ===", flush=True)
    print("Fixed script, not an LLM; no real action is possible.", flush=True)

    try:
        dispatcher = build_dispatcher()
        with TemporaryDirectory() as directory:
            ledger = DurableSimulationLedger(Path(directory) / "simulation.sqlite3")
            result = asyncio.run(run_scripted_demo(dispatcher, ledger))
            print(json.dumps(result, indent=2))
            print("Temporary simulated ledger will be removed.")
    except Exception as exc:  # noqa: BLE001 - fail closed at demo boundary
        print(f"Demo unavailable: {type(exc).__name__}: {exc}")
        print("No action or ticket was created.")
        return 1

    return 0 if result["status"] == "fictional_fallback_recorded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
