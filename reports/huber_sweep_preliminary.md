# Preliminary Huber and MSE Sweep

## Scope

This is a validation-only development experiment. Labels and
feature provenance are provisional. The tuning dates were examined
in earlier work, so these results are not an independent evaluation.
No model performance was evaluated on the test split.

- Labelled training rows: 26267.
- Model-selection dates: 2022-03-24 to 2022-03-25.
- Tuning dates: 2022-03-26 to 2022-03-30.
- Tuning rows: 4713.
- Each neural configuration trained for at most three epochs.
- LightGBM was fitted on the same training rows and evaluated on
  the same tuning rows using the same candidate feature columns.
- The Stormy + Festival slice means the intersection of both flags.

## Development results

| Model | Overall MAE | Overall RMSE | Stormy + Festival MAE | Stormy + Festival RMSE |
|---|---:|---:|---:|---:|
| Huber delta=2 | 7.0783 | 8.8239 | 15.4762 | 16.0057 |
| Huber delta=5 | 6.8950 | 8.6184 | 16.0521 | 16.4074 |
| Huber delta=8 | 6.8436 | 8.5400 | 16.3909 | 16.7431 |
| Huber delta=12 | 6.8355 | 8.5188 | 16.3355 | 16.6846 |
| MSE | 6.8307 | 8.4908 | 16.2840 | 16.6491 |
| LightGBM baseline | 6.2738 | 7.9029 | 15.6299 | 16.1123 |

Stormy rows: 1590.
Festival rows: 80.
Stormy and festival rows: 17.
N/A means the slice contained no rows.

These probabilities are uncalibrated. No model was saved or
promoted by this sweep. More tuning on these dates can overfit
them; a later test evaluation must be reported honestly.
