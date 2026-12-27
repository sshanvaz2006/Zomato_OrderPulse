# Preliminary Calibrated Huber and MSE Sweep

## Scope

Development-only comparison using provisional labels. This repeats
the Huber and MSE configurations with calibration and F1 reporting.
All validation periods were examined before and are not independent.
No model performance was evaluated on the test split.

- Training rows: 26267.
- Training negative/positive ratio: 77.6437.
- Up to three epochs per neural configuration.
- Temperature fitted on the calibration period.
- Simulated cost threshold selected on the threshold period.
- Metrics below use the later development-check period.
- LightGBM uses separate regression and classification models.
- LightGBM probabilities were clipped at 1e-7 before conversion
  to logits for temperature scaling.

## Later development-check results

| Model | MAE | RMSE | AP | PR-AUC | F1 at selected threshold | ECE after |
|---|---:|---:|---:|---:|---:|---:|
| Huber delta=2 | 7.1752 | 8.9812 | 0.0723 | 0.0674 | 0.0400 | 0.1923 |
| Huber delta=5 | 6.9729 | 8.7962 | 0.0847 | 0.0787 | 0.0000 | 0.1983 |
| Huber delta=8 | 6.9281 | 8.7307 | 0.0966 | 0.0849 | 0.0000 | 0.2065 |
| Huber delta=12 | 6.9327 | 8.7238 | 0.1098 | 0.1060 | 0.0000 | 0.2055 |
| MSE | 6.9378 | 8.7141 | 0.0997 | 0.0950 | 0.0588 | 0.2356 |
| Huber delta=12, ratio x0.5, lambda 1 | 6.8867 | 8.6772 | 0.0984 | 0.0940 | 0.0000 | 0.1324 |
| LightGBM baseline | 6.3792 | 8.0578 | 0.1089 | 0.1017 | 0.0455 | 0.0135 |

Average precision and trapezoidal PR-AUC are distinct measures.
Cost assumptions are simulated; no action or credit was issued.
The JSON results contain temperatures, thresholds, NLL, ECE
before/after and simulated costs. No model was saved or promoted.

The PRD's complete ten-run experiment table and independent
evaluation remain unfinished.
