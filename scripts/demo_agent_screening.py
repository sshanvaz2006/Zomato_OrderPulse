"""Offline demonstration of a model proposal and fail-closed screening."""

import asyncio
import json
from dataclasses import dataclass

import httpx

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.fallback import FallbackResolution
from orderpulse.agent.model_loop import run_model_loop
from orderpulse.agent.openai_client import OpenAIModelClient
from orderpulse.agent.tool_schemas import SearchPolicyArgs, ToolArguments
from orderpulse.agent.workflow import screen_proposal

ORDER_ID = "ZMT-BLR-20240712-884213"


@dataclass(frozen=True)
class DemoRecord:
    """Fictional in-memory simulation record."""

    simulation_id: str


class DemoRecorder:
    """Demonstrate the recorder interface without creating a ticket."""

    def record_escalation(
        self,
        request_id: str,
        fallback: FallbackResolution,
    ) -> DemoRecord:
        if fallback.credit_inr != 0:
            raise ValueError("The demo fallback must not issue credit")

        return DemoRecord(simulation_id=f"demo-{request_id}")


async def fictional_policy_handler(args: ToolArguments) -> dict[str, object]:
    """Return a fictional, explicitly unverified example."""
    if not isinstance(args, SearchPolicyArgs):
        raise TypeError("Expected policy-search arguments")

    return {
        "policy_verified": False,
        "chunks": [
            {
                "clause_id": "DEMO-1.2",
                "section": "cold_food",
                "text": "Fictional example only; not an official policy.",
            }
        ],
    }


async def main() -> None:
    """Run a mocked provider exchange and screen its proposal."""
    provider_calls = 0

    def mock_provider(_request: httpx.Request) -> httpx.Response:
        nonlocal provider_calls
        provider_calls += 1

        if provider_calls == 1:
            arguments = {
                "query": "cold food",
                "k": 3,
                "section": "cold_food",
                "is_gold": False,
            }

            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_zomato_policy_rag",
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        proposal = {
            "action": "ESCALATE",
            "credit_inr": 0,
            "policy_clauses": ["DEMO-1.2"],
            "customer_message": (
                "A human should review this fictional example."
            ),
            "language": "en",
            "reasoning_summary": "The example is not an official policy.",
        }

        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(proposal)}}
                ]
            },
        )

    dispatcher = ToolDispatcher(
        {"search_zomato_policy_rag": fictional_policy_handler}
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(mock_provider)
    ) as http:
        client = OpenAIModelClient(
            api_key="test-key-not-real",
            model="fictional-model",
            http_client=http,
        )

        loop_result = await run_model_loop(
            order_id=ORDER_ID,
            customer_message="My food arrived cold.",
            client=client,
            dispatcher=dispatcher,
        )

    if loop_result.status != "PROPOSAL":
        raise RuntimeError(f"Demo loop did not return a proposal: {loop_result.reason}")

    # No verified policy corpus exists. Do not promote the fictional result
    # into trusted policy evidence.
    screened = screen_proposal(
        request_id="agent-demo-1",
        model_response=loop_result.proposal,
        retrieved_clause_ids=set(),
        policies_verified=False,
        ledger=DemoRecorder(),
    )

    if screened.status != "FALLBACK" or screened.fallback is None:
        raise RuntimeError("Expected the unverified-policy fallback")

    print("=== OFFLINE AGENT SCREENING DEMO ===")
    print("Provider: mocked HTTP; no network request")
    print("Policy: fictional and unverified")
    print("Tool calls:", loop_result.tool_calls)
    print("Model-loop status:", loop_result.status)
    print("Proposal status: unscreened")
    print("Screening status:", screened.status)
    print("Fallback reason:", screened.fallback.reason)
    print("Credit INR:", screened.fallback.credit_inr)
    print("Real review ticket created: False")
    print("Recorder: fictional in-memory demonstration only")
    print("No resolution action executed.")


if __name__ == "__main__":
    asyncio.run(main())
