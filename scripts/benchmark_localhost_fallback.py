"""Benchmark the unavailable API fallback over localhost HTTP."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from collections import Counter

import httpx
import numpy as np

RISK_REQUEST = {
    "order_id": "ZMT-BLR-20240712-884213",
    "restaurant_id": "RST-BLR-04417",
    "zone_id": "BLR-KORAMANGALA-05",
    "order_placed_at": "2024-07-12T20:41:00+05:30",
    "distance_km": 4.8,
    "weather": "Stormy",
    "traffic_density": "Jam",
    "is_festival": False,
}

RESOLUTION_REQUEST = {
    "order_id": "ZMT-BLR-20240712-884213",
    "customer_id": "CUS-77120934",
    "channel": "chat",
    "message": "My order is late.",
}


async def benchmark(base_url: str, server: subprocess.Popen[bytes]) -> None:
    """Measure 200 fallback responses per endpoint, at concurrency 50."""
    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        ready = False

        for _ in range(100):
            if server.poll() is not None:
                break

            try:
                response = await client.get("/v1/health")
                if response.status_code == 200:
                    ready = True
                    break
            except httpx.RequestError:
                pass

            await asyncio.sleep(0.1)

        if not ready:
            raise RuntimeError("Temporary API server did not become ready")

        async def measure(path: str, payload: dict[str, object]) -> None:
            semaphore = asyncio.Semaphore(50)

            async def request() -> tuple[int, float]:
                async with semaphore:
                    start = time.perf_counter()
                    response = await client.post(path, json=payload)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    return response.status_code, elapsed_ms

            outcomes = await asyncio.gather(*(request() for _ in range(200)))
            statuses = Counter(status for status, _ in outcomes)
            times = [elapsed for _, elapsed in outcomes]

            print(f"{path}: statuses={dict(statuses)}")
            print(
                f"  P50={np.percentile(times, 50):.2f} ms; "
                f"P95={np.percentile(times, 95):.2f} ms"
            )

        await measure("/v1/risk/score", RISK_REQUEST)
        await measure("/v1/agent/resolve", RESOLUTION_REQUEST)


def main() -> None:
    """Start and stop a temporary localhost server around the benchmark."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    env = os.environ.copy()
    env.pop("ORDERPULSE_SIMULATION_DB", None)

    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "orderpulse.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        asyncio.run(benchmark(f"http://127.0.0.1:{port}", server))
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        print("Temporary server stopped.")

    print("Fallback only: no model inference or successful resolution measured.")


if __name__ == "__main__":
    main()
