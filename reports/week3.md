# Week 3 - Policy Retrieval and Agent Report

## Status

This is a preliminary development report. Mentor gate-check and
sign-off are not confirmed. Official mentor policy documents were
unavailable, so the policy examples used so far are fictional and
must not be represented as Zomato policy.

## Policy retrieval

The project includes preliminary clause chunking and hybrid retrieval
components using semantic and keyword search.

A fictional four-query demonstration reported Hit@3, fractional
Recall@3 and MRR of 1.000. This small development demonstration does
not establish the PRD retrieval target on the required labelled set
or on real policy documents.

## Agent and safeguards

The project includes preliminary tool schemas, a tool-call budget,
a model loop, input screening, a simulated ledger and fallback
components. The dispatcher disables action execution, and the current
API resolution path safely falls back rather than issuing credits.

An offline fictional end-to-end demonstration used a temporary SQLite
simulation record. This is not a real refund, a real review ticket,
or an audit-grade production ledger.

The optional online-screening adapter and wrapper have mock tests.
Live Azure screening and API integration have not been verified.
No-detection from a screen is not authorisation to take an action.

## Input-guard development evaluation

On 40 fictional, hand-authored attack cases, the preliminary local
guard routed 10 to review and 30 reached a fake model. Of 10 benign
controls, nine were allowed and one was routed to review.

These cases are a development check, not an independent security
evaluation. The result does not meet the requirement to block or
escalate all 40 injection cases. The guard must not be relied on as
the sole protection for any action.

## Remaining work

- Obtain mentor policies or clearly retain fictional-policy limitations.
- Build and evaluate the required labelled retrieval and tool-call sets.
- Complete and report faithfulness, compliance and injection evaluations.
- Produce the five required annotated agent traces.
- Verify deterministic policy enforcement, masking and audit behaviour.
- Complete the separate reports/agent_eval_v1.md report.
- Obtain mentor gate-check and sign-off.

No real credits, payments or review tickets are created by these
fictional demonstrations.

## Fictional retrieval development checkpoint

The fictional corpus contains 12 documents and 48 unverified
clauses. On 60 hand-authored development queries, alpha 0.7
returned the single assigned relevant clause in 58 of 60 cases
(Recall@3/Hit@3 0.9667; MRR@3 0.9417).

This set is not independent. Other clauses may also be relevant,
and no real-policy relevance or compliance is established.
A separate held-out evaluation is still required.

Fictional vectors and index artifacts are included, but the
multilingual model weights are not bundled. Semantic query
encoding requires the model to be available in the local cache.
