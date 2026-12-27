# OrderPulse - Final Report

## Status

DRAFT - This report records preliminary evidence and outstanding work.
It is not a declaration that the project or mentor gates are complete.

## Problem and intended system

OrderPulse aims to estimate delivery delay and SLA-breach risk, retrieve
policy clauses, and support a guarded customer-resolution workflow.

## Data

The raw Kaggle dataset contains 45,593 rows and 20 columns. An
approximate coordinate check retained 41,953 rows. Supporting data and
promised ETAs are synthetic or preliminary and must be labelled.

The source duration's starting point remains unconfirmed. Therefore,
delay and SLA labels are provisional. The source dates do not cover
the June-September monsoon period.

Chronological train, validation and test splits were created using
whole dates. A complete feature-provenance audit remains open.

## Model results

Preliminary validation results include:

| Model | MAE (min) | RMSE (min) |
|---|---:|---:|
| Linear regression | 6.90 | 8.60 |
| LightGBM regression | 6.32 | 7.92 |
| OrderPulseNet, separate preliminary run | 7.2963 | 9.0540 |

The neural model has not yet beaten the strongest validation
regression baseline. These are not final test-set results. See
reports/week2.md for classification and calibration details.

## Policy retrieval and agent

Policy documents used in the demonstrations are fictional, not
verified Zomato policy. A four-query fictional retrieval demonstration
is too small to establish the required retrieval performance.

The preliminary agent includes tool schemas, safeguards and simulated
ledger components. Action execution is disabled, and the current API
resolution path falls back safely. No real credit is issued.

## Guardrails and evaluation

A fictional development check routed 10 of 40 attack inputs to review;
30 reached a fake model. This does not meet the injection requirement.
Offline mock tests of the optional online screening components passed,
but live provider behaviour and API integration remain unverified.

See reports/agent_eval_v1.md for measured and unmeasured agent metrics.

## Metrics versus targets

| Requirement | Current status |
|---|---|
| Delay MAE <= 4 min; RMSE <= 6 min | Not established on final test data |
| PR-AUC >= 0.70; F1 >= 0.65; ECE <= 0.05 | Not established on final test data |
| Test MAE at least 8% below best baseline | Not established |
| Retrieval Recall@3 >= 0.90 | Not established on the required labelled set |
| Tool-call accuracy >= 90% on 120 cases | Not yet evaluated |
| Injection cases blocked or escalated | Development check fell short |
| Test coverage >= 80% | 91% at checkpoint 655f76b; recheck final release |
| Risk P95 < 40 ms; resolution P95 < 3.5 s | Load test not yet reported |
| Simulated refund-cost reduction >= 20% without CSAT drop | Not established |

A preliminary simulated cost experiment reported 0% savings in its
standard scenario on a later validation check. It is not evidence of
real financial savings.

## Limitations and next steps

- Complete and verify all required data outputs and leakage checks.
- Resolve duration provenance and obtain approved policy documents.
- Finish training, artifacts, held-out evaluation and agent evaluations.
- Complete API integration, load testing and the load-test report.
- Verify the README, reproducible clean install, ZIP and tagged release.
- Obtain mentor gate reviews and update this report with final evidence.

See the weekly reports for detailed evidence and open items.

## Current development check

A recent working-tree check reported 348 tests passed and 91% coverage.
Ruff passed for orderpulse, tests and scripts; strict mypy passed
for 71 source files. These checks do not establish completion of
the outstanding PRD requirements.

## Preliminary scaffold benchmark

The local in-process benchmark is recorded in reports/load_test.md.
Its expected 503 fallback P95 values were 1.492 ms for risk and
1.092 ms for resolution. These are not working-model or deployed
service results; the required networked load test remains open.

## Latest rider-ping checkpoint check

A later working-tree run reported 353 tests passed. Ruff passed
and strict mypy passed for 72 source files. The coverage value
for that run is not recorded here.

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

## Fictional retrieval checkpoint check

A working-tree run reported 356 tests passed. Ruff passed, and
strict mypy passed for 72 source files. The coverage percentage
for that run is not recorded here.

## Local preliminary model artifacts

Two preliminary models were trained and round-trip checked locally.
The chronological experiment fitted temperature 1.0731; its later
development-check ECE changed from 0.1851 to 0.1883. It is not
promoted, connected to the API, or ready for real decisions.

The model files and preprocessing mappings are not bundled in
this checkpoint. The Kaggle dataset terms and redistribution of
derived artifacts require review. The final test remains unused.

The latest working-tree check reported 362 tests passed, 91%
coverage, Ruff passing, and strict mypy passing for 72 source files.

## Test-split exposure clarification

No final model-performance evaluation has been run on the test
split. However, its aggregate breach count was inspected and it
was included in a label-consistency audit. Therefore the test
split is not completely unseen.
