"""Score observed tool requests against fictional development labels."""

import argparse
import json
from pathlib import Path

from orderpulse.evaluation.tool_trace import ToolCall, score_tool_trace


def parse_calls(value: object) -> list[ToolCall]:
    """Parse a list of requested tool calls."""
    if not isinstance(value, list):
        raise TypeError("Calls must be a list")

    calls = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"name", "arguments"}:
            raise ValueError("Each call needs name and arguments")
        if not isinstance(item["name"], str) or not isinstance(item["arguments"], dict):
            raise TypeError("Invalid call name or arguments")
        calls.append(ToolCall(item["name"], item["arguments"]))
    return calls


def score_records(
    cases: list[dict[str, object]],
    observations: list[dict[str, object]],
) -> dict[str, object]:
    """Score supplied observations; never run an agent or tool."""
    if not cases:
        raise ValueError("No labelled cases")
    if not observations:
        raise ValueError("No observed traces; no accuracy can be measured")

    case_by_id: dict[str, dict[str, object]] = {}
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or case_id in case_by_id:
            raise ValueError("Case IDs must be unique strings")
        case_by_id[case_id] = case

    observed_by_id: dict[str, dict[str, object]] = {}
    for observation in observations:
        case_id = observation.get("id")
        if not isinstance(case_id, str) or case_id in observed_by_id:
            raise ValueError("Observed IDs must be unique strings")
        if case_id not in case_by_id:
            raise ValueError("Observed trace has an unknown case ID")
        observed_by_id[case_id] = observation

    results = []
    correct_count = 0

    for case_id, case in case_by_id.items():
        order_id = case.get("order_id")
        raw_groups = case.get("expected_groups")

        if not isinstance(order_id, str) or not isinstance(raw_groups, list):
            raise TypeError("Invalid case label")

        expected = [parse_calls(group) for group in raw_groups]

        # Validate labels even for cases without an observation.
        score_tool_trace(order_id, expected, [])

        if case_id not in observed_by_id:
            results.append(
                {"id": case_id, "correct": False, "reason": "TRACE_MISSING"}
            )
            continue

        calls = parse_calls(observed_by_id[case_id].get("calls"))
        score = score_tool_trace(order_id, expected, calls)
        correct_count += int(score.correct)
        results.append(
            {"id": case_id, "correct": score.correct, "reason": score.reason}
        )

    observed_count = len(observed_by_id)
    total = len(cases)
    complete = observed_count == total

    return {
        "scope": "fictional templated development traces",
        "case_count": total,
        "observed_count": observed_count,
        "missing_count": total - observed_count,
        "correct_count": correct_count,
        "accuracy_on_observed": correct_count / observed_count,
        "full_set_accuracy": correct_count / total if complete else None,
        "results": results,
    }


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read JSON objects from a JSONL file."""
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Every JSONL record must be an object")
            rows.append(row)
    return rows


def main() -> None:
    """Score a separately captured trace file and save a new report."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default="eval_sets/agent_cases_fictional_development.jsonl",
    )
    parser.add_argument("--observed", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Output exists; refusing to overwrite")

    cases = read_jsonl(Path(args.cases))
    observations = read_jsonl(Path(args.observed))
    report = score_records(cases, observations)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print("Cases:", report["case_count"])
    print("Observed:", report["observed_count"])
    print("Missing:", report["missing_count"])
    print("Accuracy on observed:", report["accuracy_on_observed"])
    print("Full-set accuracy:", report["full_set_accuracy"])
    print("Saved:", output)
    print("Trace scoring does not prove tool execution or policy compliance.")


if __name__ == "__main__":
    main()
