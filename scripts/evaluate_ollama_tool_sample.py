"""Small fictional development diagnostic for the local Ollama agent."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from orderpulse.agent.model_loop import run_model_loop
from scripts.demo_ollama_tool_loop import MODEL, LocalOllamaClient
from scripts.evaluate_fictional_tool_traces import read_jsonl, score_records
from scripts.evaluate_scripted_tool_baseline import RecordingDispatcher


def select_sample(
    cases: list[dict[str, object]],
    count: int,
) -> list[dict[str, object]]:
    """Choose evenly spaced development inputs deterministically."""
    if count < 1 or count > len(cases):
        raise ValueError("Sample size must be between 1 and input count")

    if count == 1:
        return [cases[0]]

    indices = [
        round(index * (len(cases) - 1) / (count - 1))
        for index in range(count)
    ]
    return [cases[index] for index in indices]


async def run_case(case: dict[str, object]) -> dict[str, object]:
    """Capture dispatcher calls for one fictional input."""
    case_id = case.get("id")
    order_id = case.get("order_id")
    message = case.get("customer_message")

    if not all(isinstance(value, str) for value in (case_id, order_id, message)):
        raise ValueError("Input requires string id, order_id and message")

    dispatcher = RecordingDispatcher()
    client = LocalOllamaClient()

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
        "diagnostic": client.last_diagnostic,
        "tool_calls_counted": result.tool_calls,
    }


async def collect(sample: list[dict[str, object]]) -> list[dict[str, object]]:
    """Run cases sequentially to avoid overloading the local model."""
    observations = []
    for index, case in enumerate(sample, 1):
        print(f"Running fictional case {index}/{len(sample)}...", flush=True)
        observations.append(await run_case(case))
    return observations


def output_paths(prefix: str) -> tuple[Path, Path]:
    """Create separate trace and report paths for a named sample."""
    if not prefix.strip():
        raise ValueError("Output prefix must not be blank")

    return Path(f"{prefix}_traces.jsonl"), Path(f"{prefix}_report.json")


def main() -> None:
    """Capture a small sample before loading its expected labels."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--output-prefix",
        default="reports/ollama_tool_sample",
    )
    args = parser.parse_args()

    traces_path, report_path = output_paths(args.output_prefix)
    if traces_path.exists() or report_path.exists():
        raise FileExistsError("Sample output already exists; refusing to overwrite")

    inputs = read_jsonl(Path("eval_sets/agent_inputs_fictional_development.jsonl"))
    sample = select_sample(inputs, args.limit)
    adapter_hash = hashlib.sha256(
        Path("scripts/demo_ollama_tool_loop.py").read_bytes()
    ).hexdigest()
    observations = asyncio.run(collect(sample))

    selected_ids = {item["id"] for item in sample}
    all_labels = read_jsonl(Path("eval_sets/agent_cases_fictional_development.jsonl"))
    labels = [case for case in all_labels if case["id"] in selected_ids]
    report = score_records(labels, observations)

    report["sample_exact_match_accuracy"] = report.pop("full_set_accuracy")
    report["full_fixture_case_count"] = len(inputs)
    report["model"] = MODEL
    report["adapter_file_sha256"] = adapter_hash
    report["sample_selection"] = "evenly spaced fictional development inputs"
    report["loop_reasons"] = dict(Counter(
        str(item["loop_reason"]) for item in observations
    ))
    report["limitations"] = (
        "Small non-independent development sample; fake tool results; "
        "exact-match trace labels; membership flag not supplied to the "
        "model loop. This is not the 120-case PRD result, policy compliance "
        "or an action-execution evaluation. Some rejected requests may be "
        "blocked before reaching the recorded dispatcher."
    )

    with traces_path.open("x", encoding="utf-8", newline="\n") as handle:
        for item in observations:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    with report_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print("\n=== LOCAL LLM DEVELOPMENT SAMPLE ===")
    print("Cases:", report["case_count"])
    print("Observed:", report["observed_count"])
    print("Exact-match traces:", report["correct_count"])
    print("Sample accuracy:", report["sample_exact_match_accuracy"])
    print("Loop reasons:", report["loop_reasons"])
    print("Saved:", traces_path, "and", report_path)
    if len(sample) < len(inputs):
        print("This is not the 120-case PRD evaluation.")
    else:
        print("This is a templated development fixture run, not an independent evaluation.")


if __name__ == "__main__":
    main()
