# OrderPulse Evaluator Guide

For the current demo and limitations, start with [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Current status

OrderPulse is a development prototype, not a production service. It includes
data preparation, experimental models, fictional-policy retrieval, agent
safeguards and a FastAPI scaffold.

The validated risk service, verified policy corpus and complete resolution
agent are not available. Real credit, wallet, notification and ticket actions
are not implemented.

## Setup

Use Windows with Python 3.13 and follow the installation commands in README.md.
Installation requires internet access and substantial disk space. The lock
file is a development-environment snapshot. An earlier Windows snapshot
was installed in a fresh virtual environment; the latest ZIP has only been
checked using the existing environment. Offline dependency installation
and a fresh install of the latest ZIP remain unverified.

## Run the offline demonstration

From the project root, run:

    .\.venv\Scripts\python.exe -m scripts.demo_end_to_end

The demonstration uses fictional tool results and policy examples. It shows
investigation, retrieval, a safe fallback and a temporary simulation record.
It does not issue credit, notify a customer or create a real support ticket.

An observed run returned POLICY_UNAVAILABLE and zero credit. That is a safe
fallback, not evidence of real-policy compliance.

## Run checks

    .\.venv\Scripts\python.exe -m pytest -q --cov=orderpulse
    .\.venv\Scripts\python.exe -m ruff check orderpulse tests scripts
    .\.venv\Scripts\python.exe -m mypy --strict orderpulse

At Git checkpoint 655f76b, the full test run had 312 passing tests and 91%
coverage. Run the commands above for current results.

## API scaffold

    .\.venv\Scripts\python.exe -m uvicorn orderpulse.api.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/docs locally. Health reports degraded status.
The risk and resolution endpoints currently return safe unavailable
responses. A fallback does not mean a real review ticket was created.

## Preliminary model results

The three-epoch OrderPulseNet experiment used eight candidate numeric features,
24 placeholder slots and provisional labels. Its validation MAE was
7.2963 minutes and trapezoidal PR-AUC was 0.0831.

A later chronological validation check had MAE 7.3885 minutes, PR-AUC 0.0639,
and ECE 0.1851 before versus 0.1883 after temperature scaling. The later check
contained 33 breach cases and had been part of previously examined validation
data. Under the stated simulated cost assumptions, savings were 0%.

These are preliminary development results, not final test results. They do
not meet the PRD targets, and the probabilities are not ready for use.

## Data and policy limitations

- The raw Kaggle dataset is not included in Git. Check its terms before sharing.
- The source delivery-duration start point is unconfirmed.
- Synthetic prep logs, attributes and example policies are not official records.
- The mentor policy corpus is unavailable; policy compliance and real-policy
  retrieval quality have not been established.
- Prediction-time availability of all candidate features remains unverified.
- Preliminary model and preprocessing artifacts were saved locally,
  but are not bundled, promoted or connected to the API. Test labels
  were inspected in aggregate; test model performance was not evaluated.
- The optional hosted-model adapter is not connected to the API and has not
  been established as a live, policy-compliant agent.

## Current development check

A recent working-tree check reported 348 tests passed and 91% coverage.
Ruff passed for orderpulse, tests and scripts; strict mypy passed
for 71 source files. These checks do not establish completion of
the outstanding PRD requirements.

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
derived artifacts require review. Test labels were inspected in aggregate,
but no test-set model-performance evaluation has been run.

The latest working-tree check reported 362 tests passed, 91%
coverage, Ruff passing, and strict mypy passing for 72 source files.

## Offline evaluator walkthrough

Run the portable fictional fallback demonstration:

    .\.venv\Scripts\python.exe -m scripts.demo_evaluator_walkthrough

Optionally add the fictional corpus search. This requires the
multilingual embedding model to be available in the local cache:

    .\.venv\Scripts\python.exe -m scripts.demo_evaluator_walkthrough --with-retrieval

The additional --with-local-model flag requires a separately saved
local preliminary model artifact, which is not included in Git.

These are separate demonstrations, not an integrated live agent.
The default uses fictional risk and policy fixtures, issues no
credit and creates no real support ticket. Its simulation database
is temporary. Fictional corpus results are not verified policies.
One observed late-order query ranked a cold-drink clause first and
a delay clause third; rankings require review. Preliminary model
outputs are not approved for real decisions.

## Fictional API model demonstrations

Two development-only endpoints demonstrate preliminary local inference:

- GET /v1/demo/fictional-risk scores one fabricated example.
- POST /v1/demo/risk-from-features scores explicitly supplied fictional features.

Run the API from the project root. These endpoints require the local
preliminary_chronological_v1 artifact; without it they return HTTP 503.
The artifact is preliminary and is not a promoted model.

Scores are not adequately calibrated and must not be used for real orders
or resolution actions. These demos do not execute actions or create audits.
The PRD risk and resolution routes still return their safe unavailable
responses. This is not an integrated agent or an independent evaluation.

[Fictional integrated investigation](INTEGRATED_DEMO.md)
