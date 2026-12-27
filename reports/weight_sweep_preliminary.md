# Preliminary Class-Weight and Loss-Weight Sweep

## Scope

Development-only comparison using provisional labels. Huber delta
12 was selected using previously examined validation dates. The
later check has also been examined before and is not independent.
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
| ratio x0.5, lambda 5 | 6.8916 | 8.6841 | 0.1192 | 0.1143 | 0.0000 | 0.1254 |
| ratio x1, lambda 5 | 6.9327 | 8.7238 | 0.1098 | 0.1060 | 0.0000 | 0.2055 |
| ratio x2, lambda 5 | 6.9851 | 8.7737 | 0.1090 | 0.1050 | 0.0000 | 0.2669 |
| ratio x1, lambda 1 | 6.9088 | 8.6962 | 0.0814 | 0.0791 | 0.0000 | 0.2342 |
| ratio x1, lambda 10 | 7.0200 | 8.8163 | 0.0849 | 0.0791 | 0.0465 | 0.1943 |
| LightGBM baseline | 6.3792 | 8.0578 | 0.1089 | 0.1017 | 0.0455 | 0.0135 |

Average precision and trapezoidal PR-AUC are distinct measures.
Cost assumptions are simulated; no action or credit was issued.
The JSON results contain temperatures, thresholds, NLL, ECE
before/after and simulated costs. No model was saved or promoted.

The PRD's complete ten-run experiment table and independent
evaluation remain unfinished.
