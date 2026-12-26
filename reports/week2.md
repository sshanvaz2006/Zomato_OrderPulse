# Week 2 - Model Development Report

## Status

Preliminary development report. Mentor gate-check and sign-off are
not confirmed. No independent final test-set model evaluation has
been reported.

The source delivery-duration starting point is unconfirmed. Promised
ETAs and resulting delay and SLA labels are synthetic and provisional.
Metrics below are not evidence of real-world production performance.

## Model choice

OrderPulseNet is a preliminary multi-input, multitask PyTorch model
for delay regression and SLA-breach classification. It was selected
for experimentation because the project requirements call for a
multitask neural network. Its current inputs include placeholders,
and real text embeddings have not yet been integrated into the
reported experiment.

The network has not yet demonstrated that it beats the strongest
validation baseline. It should not be presented as a final promoted
model.

## Chronological validation baselines

| Model | MAE (min) | RMSE (min) |
|---|---:|---:|
| Zero-delay prediction | 15.41 | 18.60 |
| Linear regression | 6.90 | 8.60 |
| LightGBM regression | 6.32 | 7.92 |

| Classifier | Average precision | F1 at threshold 0.5 |
|---|---:|---:|
| Logistic regression | 0.1454 | 0.0000 |
| LightGBM classifier | 0.1293 | 0.1045 |

Validation breach prevalence was approximately 1.67%.

## Preliminary OrderPulseNet experiment

A separate three-epoch experiment used 26,267 labelled training
rows and 6,581 validation rows. It used eight numeric features,
24 dense placeholders and placeholder inputs for some other
features. The best epoch was epoch 3.

| Validation metric | Result |
|---|---:|
| MAE | 7.2963 min |
| RMSE | 9.0540 min |
| Average precision | 0.0859 |
| Trapezoidal PR-AUC | 0.0831 |
| F1 at uncalibrated threshold 0.5 | 0.1053 |

This validation MAE is worse than the LightGBM baseline's 6.32 min.
Average precision and trapezoidal PR-AUC are distinct metrics and
are reported separately.

## Calibration and cost experiment

A later chronological validation experiment fitted temperature
scaling and examined a simulated business-cost threshold. On its
later validation check, NLL changed from 0.3157 to 0.3139, while ECE
changed from 0.1851 to 0.1883. Calibration did not improve both
measures.

The selected threshold was 0.95; standard-scenario simulated savings
were 0% on the later check. These are fictional cost assumptions,
not real refund savings. Earlier examination of validation data means
this later check is not an unbiased final evaluation.

See reports/orderpulsenet_preliminary_experiment.md for the separate
preliminary experiment. Do not combine metrics from different runs
as though they came from one model.

## Remaining work

- Confirm feature availability and resolve the duration definition.
- Complete the required loss sweeps, ablations and slice evaluations.
- Compare calibrated models and select thresholds without test leakage.
- Save and verify model, preprocessing and calibration artifacts.
- Evaluate the selected model once on the untouched test split.
- Compare all final metrics with the PRD targets and strongest baseline.
- Obtain mentor gate-check and sign-off.

The PRD targets are goals; the preliminary results above do not
establish that those targets have been met.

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
