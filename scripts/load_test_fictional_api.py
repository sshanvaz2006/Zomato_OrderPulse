"""Small local HTTP load check for the fictional investigation endpoint."""

import json
import math
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://127.0.0.1:8000/v1/demo/fictional-investigation"
REQUESTS = 30
WORKERS = 5
OUTPUT = Path("reports/fictional_http_load_development.json")


def percentile(values: list[float], fraction: float) -> float:
    """Return a nearest-rank percentile."""
    if not values or not 0 < fraction <= 1:
        raise ValueError("Values and a percentile between 0 and 1 are required")
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def request_once() -> dict[str, object]:
    """Send one fixed fictional request to the local server."""
    started = time.perf_counter()
    status: int | str = "NETWORK_ERROR"
    valid = False
    error = None

    try:
        request = urllib.request.Request(URL, data=b"", method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        with opener.open(request, timeout=15) as response:
            status = response.status
            payload = response.read(262145)

        if len(payload) > 262144:
            raise ValueError("Response too large")

        body = json.loads(payload)

        if not isinstance(body, dict):
            raise TypeError("Response is not an object")

        valid = (
            status == 200
            and body.get("scenario") == "fixed_fictional_example"
            and body.get("tool_calls_used") == 3
            and body.get("policy_verified") is False
            and body.get("fallback_reason") == "POLICY_UNAVAILABLE"
            and body.get("fallback_credit_inr") == 0
            and body.get("real_ticket_created") is False
            and body.get("real_credit_issued") is False
        )

        if not valid:
            error = "UNEXPECTED_RESPONSE"

    except urllib.error.HTTPError as exc:
        status = exc.code
        error = "HTTP_ERROR"
    except (urllib.error.URLError, TimeoutError, ValueError, TypeError, OSError) as exc:
        error = type(exc).__name__

    return {
        "status": status,
        "valid_fictional_response": valid,
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "error": error,
    }


def main() -> None:
    """Run the bounded local check and save a development report."""
    if OUTPUT.exists():
        raise FileExistsError("Report exists; refusing to overwrite")

    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()

    print(f"Sending {REQUESTS} fictional requests with {WORKERS} workers...")
    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        results = list(executor.map(lambda _: request_once(), range(REQUESTS)))

    total_seconds = time.perf_counter() - started
    successful_times = [
        float(item["elapsed_ms"])
        for item in results
        if item["valid_fictional_response"] is True
    ]

    report = {
        "scope": "local fictional endpoint development load check",
        "client_git_revision": revision,
        "requests": REQUESTS,
        "workers": WORKERS,
        "statuses": dict(Counter(str(item["status"]) for item in results)),
        "valid_fictional_responses": len(successful_times),
        "failed_or_unexpected_responses": REQUESTS - len(successful_times),
        "total_seconds": round(total_seconds, 3),
        "successful_p50_ms": (
            round(percentile(successful_times, 0.50), 3)
            if successful_times else None
        ),
        "successful_p95_ms": (
            round(percentile(successful_times, 0.95), 3)
            if successful_times else None
        ),
        "limitations": (
            "Local fictional fixtures only, 30 requests and 5 workers. "
            "Not the real risk or resolution service, not a production load "
            "test, and not evidence of meeting PRD latency targets. "
            "The separately running server revision is not independently verified."
        ),
    }

    with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(json.dumps(report, indent=2))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
