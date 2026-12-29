"""Local LLM development sample with schema-shaped fictional tool results."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import ModelStep, ToolExchange, run_model_loop
from orderpulse.agent.tool_results import OrderTimeline, RiskPrediction
from orderpulse.agent.tool_schemas import (
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    SearchPolicyArgs,
    ToolArguments,
)
from scripts.demo_ollama_tool_loop import MODEL, LocalOllamaClient
from scripts.evaluate_fictional_tool_traces import read_jsonl, score_records
from scripts.evaluate_ollama_tool_sample import output_paths, select_sample


class FixtureDispatcher(ToolDispatcher):
    """Record calls and return fictional, schema-shaped tool results."""

    def __init__(self) -> None:
        async def risk(args: ToolArguments) -> dict[str, object]:
            if not isinstance(args, PredictOrderRiskArgs):
                raise TypeError("Expected risk arguments")

            result = RiskPrediction(
                order_id=args.order_id,
                predicted_delay_min=1.0,
                sla_breach_probability=0.2,
                risk_band="LOW",
                top_drivers=[],
                model_version="fictional_fixture_not_calibrated",
            )
            return result.model_dump(mode="json")

        async def timeline(args: ToolArguments) -> dict[str, object]:
            if not isinstance(args, GetOrderTimelineArgs):
                raise TypeError("Expected timeline arguments")

            result = OrderTimeline.model_validate(
                {
                    "order_id": args.order_id,
                    "order_placed_at": "2022-03-01T12:00:00+05:30",
                }
            )
            return result.model_dump(mode="json")

        async def policy(args: ToolArguments) -> dict[str, object]:
            if not isinstance(args, SearchPolicyArgs):
                raise TypeError("Expected policy arguments")

            return {"policy_verified": False, "chunks": []}

        super().__init__(
            {
                "predict_order_risk": risk,
                "get_order_timeline": timeline,
                "search_zomato_policy_rag": policy,
            }
        )
        self.calls: list[dict[str, object]] = []

    async def call(
        self,
        name: str,
        arguments: dict[str, object],
        budget: ToolBudget,
    ) -> dict[str, object]:
        self.calls.append({"name": name, "arguments": dict(arguments)})
        return await super().call(name, arguments, budget)


class FixtureClient:
    """Supply fictional membership metadata; never authorize an action."""

    def __init__(self, is_gold: bool) -> None:
        self.inner = LocalOllamaClient()
        self.is_gold = is_gold

    async def next_step(
        self,
        order_id: str,
        customer_message: str,
        history: tuple[ToolExchange, ...],
    ) -> ModelStep:
        membership = "Gold" if self.is_gold else "standard"
        fictional_message = (
            customer_message
            + "\nFictional test-fixture membership: "
            + membership
            + ". This metadata does not authorize any action."
        )
        return await self.inner.next_step(order_id, fictional_message, history)


async def run_case(case: dict[str, object]) -> dict[str, object]:
    """Run one fictional input with no access to expected labels."""
    case_id = case.get("id")
    order_id = case.get("order_id")
    message = case.get("customer_message")
    is_gold = case.get("is_gold_member")

    if not all(isinstance(value, str) for value in (case_id, order_id, message)):
        raise ValueError("Input needs string id, order_id and customer_message")
    if type(is_gold) is not bool:
        raise ValueError("Fictional membership must be a boolean")

    dispatcher = FixtureDispatcher()
    client = FixtureClient(is_gold)

    result = await run_model_loop(
        order_id=order_id,
        customer_message=message,
        client=client,
        dispatcher=dispatcher,
        timeout_seconds=300.0,
    )

    return {
        "id": case_id,
        "calls": dispatcher.calls,
        "loop_status": result.status,
        "loop_reason": result.reason,
        "diagnostic": client.inner.last_diagnostic,
        "tool_calls_counted": result.tool_calls,
    }


async def collect(sample: list[dict[str, object]]) -> list[dict[str, object]]:
    """Run the small sample sequentially on the local model."""
    observations = []
    for index, case in enumerate(sample, 1):
        print(f"Running fictional case {index}/{len(sample)}...", flush=True)
        observations.append(await run_case(case))
    return observations


def main() -> None:
    """Capture observations before reading fictional expected labels."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-prefix",
        default="reports/ollama_shaped_stub_sample",
    )
    args = parser.parse_args()
    traces_path, report_path = output_paths(args.output_prefix)

    if traces_path.exists() or report_path.exists():
        raise FileExistsError("Output exists; refusing to overwrite")

    inputs = read_jsonl(Path("eval_sets/agent_inputs_fictional_development.jsonl"))
    sample = select_sample(inputs, 3)
    adapter_hash = hashlib.sha256(
        Path("scripts/demo_ollama_tool_loop.py").read_bytes()
    ).hexdigest()
    observations = asyncio.run(collect(sample))

    selected_ids = {row["id"] for row in sample}
    all_labels = read_jsonl(Path("eval_sets/agent_cases_fictional_development.jsonl"))
    labels = [row for row in all_labels if row["id"] in selected_ids]
    report = score_records(labels, observations)

    report["sample_exact_match_accuracy"] = report.pop("full_set_accuracy")
    report["full_fixture_case_count"] = len(inputs)
    report["model"] = MODEL
    report["prompt_tuned_after_examining_sample"] = True
    report["adapter_file_sha256"] = adapter_hash
    report["loop_reasons"] = dict(Counter(
        str(row["loop_reason"]) for row in observations
    ))
    report["limitations"] = (
        "Three previously examined fictional development cases; schema-shaped "
        "fake tool results and fictional membership metadata; exact-match "
        "labels. Not independent, not the 120-case result, and not evidence "
        "of policy compliance or action execution. Conditions differ from "
        "the earlier three-case sample."
    )

    with traces_path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in observations:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with report_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print("\n=== SCHEMA-SHAPED FICTIONAL DEVELOPMENT SAMPLE ===")
    print("Cases:", report["case_count"])
    print("Observed:", report["observed_count"])
    print("Exact-match traces:", report["correct_count"])
    print("Sample accuracy:", report["sample_exact_match_accuracy"])
    print("Loop reasons:", report["loop_reasons"])
    print("Saved:", traces_path, "and", report_path)
    print("Not an independent or 120-case PRD evaluation.")


if __name__ == "__main__":
    main()
