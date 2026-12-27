# Preliminary localhost fallback benchmark

A temporary Uvicorn server was tested over localhost using HTTPX, with up to
50 concurrent requests and 200 requests per endpoint. The optional simulation
database was disabled. The server was stopped after the check.

| Endpoint | Responses | P50 | P95 |
|---|---:|---:|---:|
| Risk score | 200 x 503 | 456.81 ms | 2351.62 ms |
| Agent resolve | 200 x 503 | 308.46 ms | 1248.55 ms |

This measured unavailable fallback responses, including client and localhost
HTTP overhead. It did not exercise model inference, policy retrieval, a
working agent, database audit writes or successful responses. There was no
separate endpoint warm-up. Results are a single development run, not a
production load test or evidence that PRD successful-service targets are met.
The earlier in-process benchmark is not directly comparable.

## Second run

Using scripts.benchmark_localhost_fallback, 200 requests per
endpoint at concurrency 50 all returned 503. Risk P50/P95:
315.43/934.00 ms. Resolution P50/P95: 226.48/902.16 ms.
This remains a localhost fallback measurement, not a successful
service or model-inference benchmark.
