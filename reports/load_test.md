# API Scaffold Load Test - Preliminary

## Scope

This is an in-process development benchmark of the current fallback
scaffold using fictional requests and HTTPX ASGITransport. It does not
start a server, use a network, invoke a trained model, call an LLM, or
execute a real action.

Both endpoints returned their expected HTTP 503 fallback response.
These results are not successful production request latencies and do not
establish that the PRD latency targets have been met.

## Method

- Platform: Windows; Python 3.13.14.
- Warm-up: 10 requests per endpoint.
- Measured: 200 requests per endpoint.
- Configured concurrency limit: 10 in-process tasks.
- Durations exclude time waiting to acquire the concurrency semaphore.
- Simulation database disabled for this benchmark.
- Percentiles use NumPy's default percentile method.

## Results

| Endpoint | Expected status | P50 ms | P95 ms | Max ms | Batch wall time |
|---|---:|---:|---:|---:|---:|
| Risk fallback | 503 | 0.721 | 1.492 | 4.767 | 0.180 s |
| Resolution fallback | 503 | 0.693 | 1.092 | 1.415 | 0.154 s |

All measured responses had the expected status. Resolution responses
were also checked for zero credit and no created review ticket.

## Limitations and follow-up

This benchmark omits network and server overhead, real model inference,
policy retrieval, hosted services, persistent audit storage and realistic
traffic. In-process async tasks do not demonstrate production capacity.
Run a separate networked load test against the completed service, record
hardware and bottlenecks, and compare valid successful requests with the
PRD P95 targets before release.
