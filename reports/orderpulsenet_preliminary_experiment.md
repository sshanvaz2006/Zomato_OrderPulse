# Preliminary OrderPulseNet Experiment

## Status

Development experiment only. Labels and feature availability are provisional.
The model was not saved or connected to the API.

## Setup

- Command: `python -m scripts.train_orderpulse_preliminary`
- Chronological split; preprocessing fitted on labelled training rows only.
- Training rows: 26,267; validation rows: 6,581.
- Eight candidate numeric features and 24 zero placeholder slots.
- Restaurant and zone categories; five other categories use unknown placeholders.
- No kitchen-note text was used.
- Three epochs; best epoch selected by validation combined loss.
- Training-only positive-class weight: 77.64.
- Weighted BCE plus Huber loss; classification-loss multiplier: 5.
- Probabilities were not calibrated.

## Observed validation results

| Metric | Result |
| --- | ---: |
| Best epoch | 3 |
| MAE | 7.2963 min |
| RMSE | 9.0540 min |
| Average precision | 0.0859 |
| Trapezoidal PR-AUC | 0.0831 |
| F1 at uncalibrated threshold 0.5 | 0.1053 |

Average precision and trapezoidal PR-AUC are different metrics and are
reported separately. The 0.5 threshold is not a selected business threshold.

## Limitations

- The origin of the source delivery-duration field remains unconfirmed.
- Some candidate features still need prediction-time provenance checks.
- The model uses placeholders rather than a complete 32-feature input.
- Validation was used both to select the best epoch and report these metrics.
- No test-set evaluation was performed, and no model or preprocessing state
  was saved by this experiment.
- These results do not meet the PRD targets and must not be presented as
  production performance.
