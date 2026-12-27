# Preliminary Neural Experiment Table

Development-only results using provisional labels and features.
Validation periods were examined repeatedly; the later check is not
independent. No model performance was evaluated on the test split.

All runs used seed 42 and up to three epochs. Temperature was fitted
on the calibration period; the simulated-cost threshold was selected
on the threshold period. Metrics below are from the later check.

The standard Huber delta=12, ratio x1, lambda=5 configuration appeared
in both sweeps and is included only once. Positive-weight ratios are
multipliers of the training negative/positive class ratio.

| Run | Loss | Ratio multiplier | Lambda cls | MAE | RMSE | AP | PR-AUC | F1 | ECE after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Huber 2 | 1.0 | 5.0 | 7.1752 | 8.9812 | 0.0723 | 0.0674 | 0.0400 | 0.1923 |
| 2 | Huber 5 | 1.0 | 5.0 | 6.9729 | 8.7962 | 0.0847 | 0.0787 | 0.0000 | 0.1983 |
| 3 | Huber 8 | 1.0 | 5.0 | 6.9281 | 8.7307 | 0.0966 | 0.0849 | 0.0000 | 0.2065 |
| 4 | Huber 12 | 1.0 | 5.0 | 6.9327 | 8.7238 | 0.1098 | 0.1060 | 0.0000 | 0.2055 |
| 5 | MSE | 1.0 | 5.0 | 6.9378 | 8.7141 | 0.0997 | 0.0950 | 0.0588 | 0.2356 |
| 6 | Huber 12 | 0.5 | 1.0 | 6.8867 | 8.6772 | 0.0984 | 0.0940 | 0.0000 | 0.1324 |
| 7 | Huber 12 | 0.5 | 5.0 | 6.8916 | 8.6841 | 0.1192 | 0.1143 | 0.0000 | 0.1254 |
| 8 | Huber 12 | 2.0 | 5.0 | 6.9851 | 8.7737 | 0.1090 | 0.1050 | 0.0000 | 0.2669 |
| 9 | Huber 12 | 1.0 | 1.0 | 6.9088 | 8.6962 | 0.0814 | 0.0791 | 0.0000 | 0.2342 |
| 10 | Huber 12 | 1.0 | 10.0 | 7.0200 | 8.8163 | 0.0849 | 0.0791 | 0.0465 | 0.1943 |

AP and trapezoidal PR-AUC are different measures. F1 uses the
threshold selected using simulated costs, not a real credit policy.
The same-period LightGBM baseline had MAE 6.3792, PR-AUC 0.1017
and ECE 0.0135; see the source reports for complete baseline results.

This table does not establish that PRD performance targets or mentor
gates are met. Test evaluation, feature provenance and label definition
remain open. No model was saved or promoted by these sweeps.

Sources: huber_calibrated_sweep_preliminary.json and
weight_sweep_preliminary.json.
