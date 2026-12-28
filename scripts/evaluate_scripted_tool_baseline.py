"""Evaluate the fixed scripted client on fictional development inputs."""

import asyncio
import json
from collections import Counter
from pathlib import Path

from orderpulse.agent.budget import ToolBudget
from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import run_model_loop
from orderpulse.agent.tool_schemas import ToolArguments
from scripts.demo_scripted_tool_loop import ScriptedClient
from scripts.evaluate_fictional_tool_traces import read_jsonl, score_records


class RecordingDispatcher(ToolDispatcher):
    """Record attempted dispatcher calls before normal validation."""

    def __init__(self):
        async def fake_risk(args: ToolArguments) -> dict[str, object]:
            return {"example": "fictional risk"}

        async def fake_timeline(args: ToolArguments) -> dict[str, object]:
            return {"example": "fictional timeline"}

        async def fake_policy(args: ToolArguments) -> dict[str, object]:
            return {"policy_verified": False, "chunks": []}

        super().__init__(
            {
                "predict_order_risk": fake_risk,
                "get_order_timeline": fake_timeline,
                "search_zomato_policy_rag": fake_policy,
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


async def run_one(case: dict[str, object]) -> dict[str, object]:
    """Run one input without access to expected labels."""
    case_id = case.get("id")
    order_id = case.get("order_id")
    message = case.get("customer_message")

    if not all(isinstance(value, str) for value in (case_id, order_id, message)):
        raise ValueError("Input requires string id, order_id and customer_message")

    dispatcher = RecordingDispatcher()
    result = await run_model_loop(
        order_id=order_id,
        customer_message=message,
        client=ScriptedClient(),
        dispatcher=dispatcher,
        timeout_seconds=5.0,
    )

    return {
        "id": case_id,
        "calls": dispatcher.calls,
        "loop_status": result.status,
        "loop_reason": result.reason,
    }


async def collect(inputs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Capture one trace for each supplied input."""
    return [await run_one(case) for case in inputs]


def main() -> None:
    """Capture traces, then compare with fictional development labels."""
    inputs = read_jsonl(Path("eval_sets/agent_inputs_fictional_development.jsonl"))
    observations = asyncio.run(collect(inputs))

    labels = read_jsonl(Path("eval_sets/agent_cases_fictional_development.jsonl"))
    report = score_records(labels, observations)
    report["client_type"] = "fixed_script_not_llm"
    report["tool_results"] = "fictional_stubs"
    report["loop_reasons"] = dict(Counter(
        str(item["loop_reason"]) for item in observations
    ))
    report["limitations"] = (
        "Fictional templated development fixtures, exact-match labels, "
        "fixed scripted client and fake tool results. Not LLM accuracy, "
        "independent evaluation, policy compliance or action execution."
    )

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)
    traces_path = output_dir / "scripted_tool_baseline_traces.jsonl"
    report_path = output_dir / "scripted_tool_baseline_report.json"

    with traces_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in observations:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("=== SCRIPTED TOOL-CALL DEVELOPMENT BASELINE ===")
    print("Cases:", report["case_count"])
    print("Observed:", report["observed_count"])
    print("Correct exact-match traces:", report["correct_count"])
    print("Full-set exact-match accuracy:", report["full_set_accuracy"])
    print("Loop reasons:", report["loop_reasons"])
    print("Saved:", traces_path, "and", report_path)
    print("Fixed script and fake tools only; this is not LLM-agent accuracy.")


if __name__ == "__main__":
    main()
