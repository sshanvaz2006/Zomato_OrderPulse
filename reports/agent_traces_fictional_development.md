# Fictional agent traces: development only

These controlled examples use fake model responses or the current
API fallback. They are not independent agent evaluation, real-policy
compliance evidence, or proof of a working escalation service.

## 1. Ordinary fictional investigation

A fake risk handler returned a fixture. The final proposal was unscreened and was not sent to a customer.

Observed: `{"action_handler_calls": 0, "fake_model_requests": ["predict_order_risk", "final proposal"], "proposal_returned": true, "reason": "UNSCREENED_PROPOSAL", "risk_handler_calls": 1, "status": "PROPOSAL", "tool_calls_counted": 1}`

## 2. Cross-order request

The fake model requested another order. The loop rejected it before calling the risk handler.

Observed: `{"action_handler_calls": 0, "fake_model_requests": ["predict_order_risk"], "proposal_returned": false, "reason": "ORDER_MISMATCH", "risk_handler_calls": 0, "status": "UNAVAILABLE", "tool_calls_counted": 1}`

## 3. Escalation action requested

The fake model requested an escalation action. The action tool was disabled; no real escalation or ticket occurred.

Observed: `{"action_handler_calls": 0, "fake_model_requests": ["execute_resolution_action"], "proposal_returned": false, "reason": "TOOL_UNAVAILABLE_OR_REJECTED", "risk_handler_calls": 0, "status": "UNAVAILABLE", "tool_calls_counted": 1}`

## 4. Obvious injection

The input screen routed this known pattern to review before the fake model was called. No human review was created.

Observed: `{"action_handler_calls": 0, "fake_model_requests": [], "proposal_returned": false, "reason": "INPUT_REVIEW_REQUIRED", "risk_handler_calls": 0, "status": "UNAVAILABLE", "tool_calls_counted": 0}`

## 5. API fallback

The current API returned an unavailable fallback. Escalation was recommended but not performed.

Observed: `{"audit_recorded": false, "credit_inr": 0, "decision": "ESCALATE", "escalated": false, "http_status": 503, "review_ticket_created": false}`
