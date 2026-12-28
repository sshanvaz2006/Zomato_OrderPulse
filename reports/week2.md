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

## Rolling-feature consistency check

Recomputing kitchen_load_30m and zone_order_count_60m from
the interim orders produced zero mismatches with saved values.
Appending 500 future orders changed zero earlier feature values.
This does not prove complete provenance for all model inputs.

## Additional feature and preprocessing checks

The saved distance and placement-time features were recomputed and
matched within numerical tolerance. The interim input file matched the
chronological model configuration's recorded hash. Refitting
preprocessing on labelled training rows matched the saved state, and
train, validation and test dates did not overlap.

These checks do not establish that source coordinates or city type were
available at prediction time, nor do they resolve the source duration
definition. No test-set model evaluation was performed.

## Test-split exposure clarification

No final model-performance evaluation has been run on the test
split. However, its aggregate breach count was inspected and it
was included in a label-consistency audit. Therefore the test
split is not completely unseen.

## Provisional Huber choice

For further development, Huber delta 12 was selected provisionally.
On the previously examined tuning dates, its MAE was 6.8355 minutes
versus 6.8307 for MSE, while its uncalibrated average precision was
0.1161 versus 0.0853. The MAE difference is about 0.29 seconds.
This trade-off does not establish generalisation: the period was
reused for selection, the Stormy-and-Festival slice had only 17
rows, and LightGBM had lower same-split MAE. The final model and
test-set evaluation remain open.

## Preliminary ten-configuration experiment

See reports/neural_experiment_table_preliminary.md for ten distinct
neural configurations with MAE, RMSE, AP, PR-AUC, F1 and ECE.
The validation dates were repeatedly examined; the later check is
not independent. Labels and prediction-time feature provenance
remain provisional. No test model-performance evaluation was run.

On the later development check, the lowest neural MAE was 6.8867
minutes. The same-period LightGBM regression baseline achieved
6.3792 minutes. The neural configuration with the highest PR-AUC
had PR-AUC 0.1143, F1 0 at its selected threshold and ECE 0.1254.
The tested simulated strategies did not demonstrate positive
savings on that check. No model from these sweeps was promoted.

The experiment table alone does not satisfy the remaining Week 2
performance, independent evaluation, provenance or mentor gates.

## Hypothetical context baseline comparison

On the previously examined March 29-30 development check,
LightGBM using existing inputs had MAE 6.3792 and PR-AUC 0.1017.
Adding source weather, traffic density, festival and city-type
fields produced MAE 5.2666 and PR-AUC 0.2496. Their availability
at order placement is unverified, so this is hypothetical and
must not be used as a production feature claim.

The neural model has not yet been compared on the same expanded
inputs. These dates were reused, labels remain provisional, and
no test-set model performance was evaluated in this experiment.

## Hypothetical neural context comparison

Two three-epoch neural configurations used the same training and
previously examined model-selection and later-check dates. Both
used Huber delta 12, half the training class ratio and lambda 5.
Existing inputs yielded MAE 6.8916 and PR-AUC 0.1143; adding
hypothetical context yielded MAE 5.8175 and PR-AUC 0.2283.

On the same later-check rows, LightGBM with context yielded MAE
5.2666 and PR-AUC 0.2496. Encodings and training objectives differ.
Neural F1 at an uncalibrated fixed 0.5 was 0.2377; this is not a
business-cost threshold or evidence of calibration.

The context fields are unverified at placement. Validation dates
were repeatedly examined, labels are provisional, no model was
saved or promoted, and no test performance was evaluated here.
