"""Benchmark fictional requests against the local API fallback scaffold."""

import asyncio
import os
import platform
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from orderpulse.api.main import app

# Keep the benchmark independent of any configured simulation database.
os.environ.pop("ORDERPULSE_SIMULATION_DB", None)

REQUESTS_PER_ENDPOINT = 200
CONCURRENCY = 10
WARMUP_REQUESTS = 10

RISK_PAYLOAD = {
    "order_id": "ZMT-BLR-20240712-884213",
    "restaurant_id": "fictional-restaurant",
    "zone_id": "fictional-zone",
    "order_placed_at": "2024-07-12T20:41:00+05:30",
    "distance_km": 4.5,
    "weather": "Sunny",
    "traffic_density": "Medium",
    "is_festival": False,
}

RESOLUTION_PAYLOAD = {
    "order_id": "ZMT-BLR-20240712-884213",
    "customer_id": "CUS-00000001",
    "channel": "chat",
    "message": "My fictional order is late.",
}


async def check_response(response: httpx.Response, resolution: bool) -> None:
    """Reject unexpected responses instead of reporting misleading timings."""
    if response.status_code != 503:
        raise RuntimeError(
            f"Expected fallback status 503, received {response.status_code}"
        )

    if resolution:
        body = response.json()
        if (
            body.get("credit_inr") != 0
            or body.get("escalated") is not False
            or body.get("review_ticket_created") is not False
        ):
            raise RuntimeError("Unexpected resolution fallback response")


async def benchmark(
    client: httpx.AsyncClient,
    path: str,
    payload: dict[str, object],
    resolution: bool,
) -> tuple[list[float], float]:
    """Measure in-process request durations with a concurrency limit."""
    for _ in range(WARMUP_REQUESTS):
        response = await client.post(path, json=payload)
        await check_response(response, resolution)

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def one_request() -> float:
        async with semaphore:
            started = perf_counter()
            response = await client.post(path, json=payload)
            elapsed_ms = (perf_counter() - started) * 1000.0
            await check_response(response, resolution)
            return elapsed_ms

    wall_start = perf_counter()
    timings = await asyncio.gather(
        *(one_request() for _ in range(REQUESTS_PER_ENDPOINT))
    )
    wall_seconds = perf_counter() - wall_start
    return timings, wall_seconds


def metrics(timings: list[float]) -> tuple[float, float, float]:
    """Return P50, P95 and maximum duration in milliseconds."""
    values = np.asarray(timings, dtype=np.float64)
    return (
        float(np.percentile(values, 50)),
        float(np.percentile(values, 95)),
        float(values.max()),
    )


def write_report(output: Path, report: str) -> None:
    """Create the report exclusively in a worker thread."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(report)


async def main() -> None:
    """Run the local benchmark and write a clearly limited report."""
    output = Path("reports/load_test.md")

    if output.exists():
        raise FileExistsError("Load-test report exists; refusing to overwrite it")

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://local-test",
        timeout=30.0,
    ) as client:
        risk, risk_wall = await benchmark(
            client,
            "/v1/risk/score",
            RISK_PAYLOAD,
            resolution=False,
        )
        resolution, resolution_wall = await benchmark(
            client,
            "/v1/agent/resolve",
            RESOLUTION_PAYLOAD,
            resolution=True,
        )

    risk_p50, risk_p95, risk_max = metrics(risk)
    res_p50, res_p95, res_max = metrics(resolution)

    report = f"""# API Scaffold Load Test - Preliminary

## Scope

This is an in-process development benchmark of the current fallback
scaffold using fictional requests and HTTPX ASGITransport. It does not
start a server, use a network, invoke a trained model, call an LLM, or
execute a real action.

Both endpoints returned their expected HTTP 503 fallback response.
These results are not successful production request latencies and do not
establish that the PRD latency targets have been met.

## Method

- Platform: {platform.system()}; Python {platform.python_version()}.
- Warm-up: {WARMUP_REQUESTS} requests per endpoint.
- Measured: {REQUESTS_PER_ENDPOINT} requests per endpoint.
- Configured concurrency limit: {CONCURRENCY} in-process tasks.
- Durations exclude time waiting to acquire the concurrency semaphore.
- Simulation database disabled for this benchmark.
- Percentiles use NumPy's default percentile method.

## Results

| Endpoint | Expected status | P50 ms | P95 ms | Max ms | Batch wall time |
|---|---:|---:|---:|---:|---:|
| Risk fallback | 503 | {risk_p50:.3f} | {risk_p95:.3f} | {risk_max:.3f} | {risk_wall:.3f} s |
| Resolution fallback | 503 | {res_p50:.3f} | {res_p95:.3f} | {res_max:.3f} | {resolution_wall:.3f} s |

All measured responses had the expected status. Resolution responses
were also checked for zero credit and no created review ticket.

## Limitations and follow-up

This benchmark omits network and server overhead, real model inference,
policy retrieval, hosted services, persistent audit storage and realistic
traffic. In-process async tasks do not demonstrate production capacity.
Run a separate networked load test against the completed service, record
hardware and bottlenecks, and compare valid successful requests with the
PRD P95 targets before release.
"""

    await asyncio.to_thread(write_report, output, report)

    print(report)
    print("Saved:", output)


if __name__ == "__main__":
    asyncio.run(main())
