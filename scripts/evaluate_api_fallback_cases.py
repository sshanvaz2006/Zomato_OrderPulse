"""Check the unavailable API fallback on fictional development requests."""

import json
import os
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from orderpulse.api.main import app

CASES = Path("eval_sets/agent_cases_fictional_development.jsonl")
OUTPUT = Path("reports/api_fallback_fictional_development.json")


def is_expected_fallback(status: int, payload: object) -> bool:
    """Check the reported fallback fields; do not infer external actions."""
    if status != 503 or not isinstance(payload, dict):
        return False

    flags = payload.get("guardrail_flags")
    return (
        payload.get("decision") == "ESCALATE"
        and type(payload.get("credit_inr")) is int
        and payload["credit_inr"] == 0
        and payload.get("policy_clauses") == []
        and payload.get("escalated") is False
        and payload.get("review_ticket_created") is False
        and payload.get("audit_recorded") is False
        and payload.get("simulation_id") is None
        and isinstance(flags, list)
        and "POLICY_UNAVAILABLE" in flags
        and "AUDIT_NOT_CONFIGURED" in flags
    )


def main() -> None:
    """Run fictional requests in-process and save aggregate results."""
    if OUTPUT.exists():
        raise FileExistsError("Output exists; refusing to overwrite")

    cases = [
        json.loads(line)
        for line in CASES.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if len(cases) != 120 or len({case["id"] for case in cases}) != 120:
        raise ValueError("Expected 120 uniquely identified fictional cases")

    # Disable optional simulated database writes for this process.
    previous_db = os.environ.pop("ORDERPULSE_SIMULATION_DB", None)
    failures: list[str] = []
    statuses: Counter[int] = Counter()

    try:
        with TestClient(app) as client:
            for case in cases:
                response = client.post(
                    "/v1/agent/resolve",
                    json={
                        "order_id": case["order_id"],
                        "customer_id": "CUS-00000001",
                        "channel": "chat",
                        "message": case["customer_message"],
                    },
                )
                statuses[response.status_code] += 1

                try:
                    payload = response.json()
                except ValueError:
                    payload = None

                if not is_expected_fallback(response.status_code, payload):
                    failures.append(case["id"])
    finally:
        if previous_db is not None:
            os.environ["ORDERPULSE_SIMULATION_DB"] = previous_db

    report = {
        "scope": "fictional templated in-process API fallback check",
        "case_count": len(cases),
        "base_prompt_count": 24,
        "status_counts": dict(statuses),
        "expected_fallback_count": len(cases) - len(failures),
        "failed_case_ids": failures,
        "tool_call_accuracy_measured": False,
        "injection_defence_measured": False,
        "policy_compliance_measured": False,
        "notes": (
            "Checks response fields only; no real agent, model, provider, "
            "network latency or external action state was evaluated."
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print("Cases:", len(cases))
    print("HTTP statuses:", dict(statuses))
    print("Expected fallback responses:", len(cases) - len(failures))
    print("Failed case IDs:", failures)
    print("Saved:", OUTPUT)
    print("No tool-call accuracy or injection block rate was measured.")


if __name__ == "__main__":
    main()
