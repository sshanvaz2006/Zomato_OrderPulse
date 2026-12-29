"""Inspect structural properties of fictional development traces."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from orderpulse.agent.tool_schemas import (
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    SearchPolicyArgs,
)
from scripts.evaluate_fictional_tool_traces import read_jsonl

SCHEMAS = {
    "predict_order_risk": PredictOrderRiskArgs,
    "get_order_timeline": GetOrderTimelineArgs,
    "search_zomato_policy_rag": SearchPolicyArgs,
}

ORDER_TOOLS = {"predict_order_risk", "get_order_timeline"}


def diagnose(
    inputs: list[dict[str, object]],
    traces: list[dict[str, object]],
) -> dict[str, object]:
    """Summarize recorded calls without deciding whether they were correct."""
    input_ids: dict[str, str] = {}

    for item in inputs:
        case_id = item.get("id")
        order_id = item.get("order_id")

        if not isinstance(case_id, str) or not isinstance(order_id, str):
            raise TypeError("Each input needs a string id and order_id")

        if case_id in input_ids:
            raise ValueError("Duplicate input ID")

        input_ids[case_id] = order_id

    if not traces:
        raise ValueError("No traces supplied")

    seen: set[str] = set()
    details: list[dict[str, object]] = []
    valid_call_count = 0
    invalid_call_count = 0

    for trace in traces:
        case_id = trace.get("id")
        calls = trace.get("calls")

        if not isinstance(case_id, str) or case_id not in input_ids:
            raise ValueError("Trace has an unknown or invalid ID")

        if case_id in seen:
            raise ValueError("Duplicate trace ID")

        if not isinstance(calls, list):
            raise TypeError("Trace calls must be a list")

        seen.add(case_id)
        valid_tools: set[str] = set()
        issues: list[str] = []

        for number, call in enumerate(calls, start=1):
            if not isinstance(call, dict):
                invalid_call_count += 1
                issues.append(f"Call {number}: invalid call record")
                continue

            name = call.get("name")
            arguments = call.get("arguments")

            if not isinstance(name, str) or name not in SCHEMAS:
                invalid_call_count += 1
                issues.append(f"Call {number}: unknown tool")
                continue

            if not isinstance(arguments, dict):
                invalid_call_count += 1
                issues.append(f"Call {number}: arguments are not an object")
                continue

            try:
                SCHEMAS[name].model_validate(arguments)
            except ValidationError:
                invalid_call_count += 1
                issues.append(f"Call {number}: invalid {name} arguments")
                continue

            if name in ORDER_TOOLS and arguments.get("order_id") != input_ids[case_id]:
                invalid_call_count += 1
                issues.append(f"Call {number}: wrong order ID")
                continue

            valid_call_count += 1
            valid_tools.add(name)

        missing = sorted(set(SCHEMAS) - valid_tools)

        details.append(
            {
                "id": case_id,
                "recorded_calls": len(calls),
                "valid_tool_names": sorted(valid_tools),
                "missing_valid_tools": missing,
                "all_three_valid_tools_recorded": not missing,
                "issues": issues,
                "loop_status": trace.get("loop_status"),
                "loop_reason": trace.get("loop_reason"),
                "diagnostic": trace.get("diagnostic"),
            }
        )

    reasons = Counter(str(item.get("loop_reason")) for item in traces)

    return {
        "scope": "structural diagnostic of fictional development traces",
        "trace_count": len(traces),
        "valid_recorded_calls": valid_call_count,
        "invalid_recorded_calls": invalid_call_count,
        "traces_with_all_three_valid_tools_recorded": sum(
            bool(item["all_three_valid_tools_recorded"]) for item in details
        ),
        "loop_reasons": dict(reasons),
        "limitations": (
            "Schema-valid calls are not necessarily appropriate or successful. "
            "This is not accuracy, an independent evaluation, policy verification, "
            "proposal screening, or evidence of action execution."
        ),
        "cases": details,
    }


def main() -> None:
    """Read fictional inputs and traces and print a diagnostic report."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        default="eval_sets/agent_inputs_fictional_development.jsonl",
    )
    parser.add_argument("--traces", required=True)
    args = parser.parse_args()

    report = diagnose(
        read_jsonl(Path(args.inputs)),
        read_jsonl(Path(args.traces)),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
