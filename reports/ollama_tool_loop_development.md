# Local Ollama tool-loop development result

One fictional example was run locally with qwen2.5:1.5b.
The model requested predict_order_risk once and then returned an
unscreened proposal. It did not request the timeline or policy tools.

Screening produced POLICY_UNAVAILABLE, zero credit and a temporary
simulated ledger record. No real action or ticket was created.

This single run does not establish tool-call accuracy, injection
resistance, policy compliance, or the PRD agent target. The local
risk model is preliminary and its calibration is inadequate.

## Batched tool-call development check

After adding validated batch handling, one fictional local run
requested risk, timeline and policy search through the dispatcher.
The loop counted three calls and returned an unscreened proposal.
Unverified policy then produced a simulated zero-credit fallback.
No real action or ticket was created.

This is one development example, not the 120-case accuracy result.
The earlier three-case report applies to the earlier adapter.
