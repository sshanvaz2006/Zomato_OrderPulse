# Local Ollama tool-loop development result

One fictional example was run locally with qwen2.5:1.5b.
The model requested predict_order_risk once and then returned an
unscreened proposal. It did not request the timeline or policy tools.

Screening produced POLICY_UNAVAILABLE, zero credit and a temporary
simulated ledger record. No real action or ticket was created.

This single run does not establish tool-call accuracy, injection
resistance, policy compliance, or the PRD agent target. The local
risk model is preliminary and its calibration is inadequate.
