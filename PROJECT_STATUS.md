# OrderPulse — Project Status

OrderPulse is an offline-first development prototype, not a production service.

## Start the demo

Follow the Windows installation instructions in README.md. Then run:

    .\.venv\Scripts\python.exe -m uvicorn orderpulse.api.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 in a browser. Press Ctrl+C in PowerShell to stop.

## What works

- The browser demo shows service health, a fictional score when the optional
  local model artifact is available, a safe fallback, and a fictional investigation.
- The fictional investigation uses fixed fixtures and returns a zero-credit
  fallback because policy is unverified.
- No real credit, notification, or support ticket is created.

## Important limitations

- The real risk and resolution routes remain unavailable.
- Policies are fictional and are not verified Zomato policies.
- Model labels and some feature-availability assumptions remain provisional.
  No preliminary model is approved for real decisions.
- The agent is unfinished. A nine-case fictional development check scored
  0/9 by exact match; it was not an independent evaluation.
- A small local test returned 30 valid fictional responses out of 30 requests.
  This does not establish real-service performance or PRD latency compliance.
- Raw data, model artifacts, and cached embedding weights may not be included
  in a Git checkout. Review data terms before redistribution.

See README.md and EVALUATOR_GUIDE.md for setup and further details.
