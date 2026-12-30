# OrderPulse

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the current prototype status and demo.

OrderPulse is a delivery-risk and support-resolution prototype developed
against the internship requirements. It combines data preparation,
experimental machine learning, hybrid retrieval, agent safeguards and a
FastAPI scaffold.

> **Development status:** This is not a production system. The calibrated
> risk service, verified policy corpus and complete resolution agent are
> not yet available. No real payment or wallet integration is implemented.

## Quick start: Windows and Python 3.13

Run these commands from the project root. Internet access is needed to
install dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
```

The dependency snapshot records the versions from the development
environment. A fresh virtual environment was installed and tested on the development Windows machine; shared caches and other operating systems have not been independently checked.

See [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md) for the evaluator walkthrough.

## Offline readiness check

From a project checkout, run:

    python -m scripts.check_readiness --strict

The command prints JSON for people and automation. Exit code 0 means Python 3.13, project files and required modules were discoverable; exit code 1 means a core check failed. It does not load or validate the model, run the API, or prove a clean install. Data, preliminary artifact files and the embedding cache are reported separately and do not determine the strict exit code.

## Offline fictional demonstration

After installing dependencies, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_end_to_end
```

This demonstration uses fictional tool responses and clauses. It exercises
concurrent investigation, hybrid retrieval, the tool-call budget, a safe
fallback and a temporary SQLite simulation record.

It does not use the raw dataset, download a model, contact an LLM, issue
credit, notify a customer or create a real support ticket.

## Tests and quality checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests --cov=orderpulse --cov-report=term-missing -q
.\.venv\Scripts\python.exe -m ruff check orderpulse tests scripts
.\.venv\Scripts\python.exe -m mypy --strict orderpulse
```

At Git checkpoint 655f76b, the full test run had **312 passing tests** and
**91% coverage**. Run the checks above for current results. Coverage does not
prove that every PRD feature is complete.

## Local browser demo

Start the API using the command below, then open http://127.0.0.1:8000/demo in a browser on the same computer.

The page uses fixed fictional examples. Health and the safe resolution fallback work without the optional model artifact. The fictional model score requires the local preliminary artifact. No real credit or support ticket is created; a simulated event may be recorded if the simulation database is configured.

## API development scaffold

Start the local API with:

```powershell
.\.venv\Scripts\python.exe -m uvicorn orderpulse.api.main:app --host 127.0.0.1 --port 8000
```

- `GET /v1/health`: API liveness; reports degraded component status.
- `POST /v1/risk/score`: currently returns 503 because a validated,
  calibrated risk model is not connected.
- `POST /v1/agent/resolve`: currently returns a safe 503 fallback.
- `POST /v1/agent/resolve/stream`: streams the safe fallback with 503.

The fallback does not issue credit or create a real human-review ticket.
Interactive API documentation is available at `/docs` when the API runs.

## Preliminary validation results

These are development results, not final test results. Labels use synthetic
promised ETAs and remain provisional because the start point of the source
`Time_taken(min)` field has not been confirmed.

| Regression baseline or experiment | Validation MAE | Validation RMSE |
|---|---:|---:|
| Zero-delay prediction | 15.41 min | 18.60 min |
| Linear regression | 6.90 min | 8.60 min |
| LightGBM regression | 6.32 min | 7.92 min |
| Three-epoch weighted PyTorch experiment | 7.59 min | 9.52 min |

The weighted PyTorch experiment had validation average precision 0.0648.
In a chronological development check, temperature scaling changed ECE
from 0.2503 to 0.2790 on the later subset. The probabilities are therefore
not presented as calibrated or ready for use.

## Data, policies and limitations

- The base dataset is the PRD-specified public Kaggle food-delivery dataset.
  Raw data is not included in Git. Check the dataset's terms before sharing.
- Prep logs, restaurant attributes and demonstration clauses are synthetic.
  They are not verified Zomato records or official policy.
- The mentor policy corpus is not currently available. Retrieval examples
  are fictional and do not establish real-policy Recall@3 or compliance.
- The source delivery-duration definition requires clarification before
  final labels and rider timelines can be trusted.
- The experimental model has not met the PRD's stated targets.
- The final test split has not been evaluated in the experiments above.
- Current fallback and simulation components do not create a real ticket,
  credit, wallet transaction or customer notification.

## Submission status

The complete model pipeline, verified-policy retrieval, tool-calling agent,
durable audit integration, final API behaviour, evaluation reports and
release packaging remain in progress. Results and limitations will be
updated before final submission.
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
derived artifacts require review. The final test remains unused.

The latest working-tree check reported 362 tests passed, 91%
coverage, Ruff passing, and strict mypy passing for 72 source files.

## Preliminary data rebuild

See [DATA_REBUILD_GUIDE.md](DATA_REBUILD_GUIDE.md) for the local
six-table rebuild order, observed counts and known limitations.
