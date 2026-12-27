# Week 1 — Data Quality Report

## Dataset

- Source: Kaggle Food Delivery Dataset.
- File: data/raw/orders_base.csv
- Rows: 45,593
- Columns: 20
- Date range: 11 February 2022 to 6 April 2022.
- Unique dates: 44.
- Fully duplicated rows: 0.
- Initial memory usage: 38.69 MB.

## Issues identified

- 1,731 missing order times.
- 1,908 missing rider ratings.
- Some numeric values are stored as text.
- Delivery time includes a "(min)" text prefix.
- Some restaurant coordinates are zero or negative.

## Planned cleaning

- Standardise text and missing-value markers.
- Convert numeric columns to suitable numeric types.
- Parse dates and times.
- Investigate and handle invalid coordinates according to the PRD.
- Record the number of rows affected by each cleaning step.
- Keep the original raw CSV unchanged.

## Limitations

- The dataset dates do not cover the June–September monsoon period.
- Supporting tables will be synthetic and clearly labelled.
- Data cleaning and the time-based split are not yet complete.
## Basic cleaning progress

- Standardised spaces and missing-value markers in text columns.
- Converted selected fields to numeric and date types.
- Added 5 automated tests for basic cleaning.

## Coordinate inspection

- 41,522 rows were already inside the approximate validation box.
- 431 rows were inside the box after correcting negative signs.
- 3,640 rows remained invalid or outside the box.
- 41,953 rows were returned by the coordinate-cleaning function.
- Added 4 automated tests for coordinate cleaning.
- The original raw CSV remains unchanged.
- No cleaned dataset has been saved yet.
## Time-based split

After coordinate cleaning:

- Training: 26,948 orders, 11 February–23 March 2022.
- Validation: 6,784 orders, 24–30 March 2022.
- Test: 6,621 orders, 31 March–6 April 2022.
- Missing order timestamps: 1,600 orders, kept separately.
- Total accounted for: 41,953 orders.
- Dates do not overlap between the splits.
- Added 5 automated tests for the split.
- All 19 tests passed.

The split uses whole dates in approximately 70% / 15% / 15%
proportions. No split files have been saved yet.
## Distance calculation

- Implemented the Haversine formula using NumPy.
- Added 4 automated tests for the distance function.
- Inspected 41,953 coordinate-valid orders.
- Missing distances: 0.
- Shortest straight-line distance: 1.47 km.
- Median straight-line distance: 9.19 km.
- Longest straight-line distance: 20.97 km.
- Orders above 30 km: 0.
- These distances are estimates, not road-route distances.
## Simulated labels and data leakage

- The SLA-breach label uses a synthetic promised ETA.
- Among 40,839 orders with labels, 539 are breaches (1.32%).
- The chronological test split contains 73 breach examples.
- The source dataset covers only 44 unique dates, so the test
  period is seven days rather than a full month.
- Missing labels and missing order timestamps are kept visible
  in the inspection results.

### Leakage precautions

- Actual delivery time is used to create the target, not as an
  input feature at order placement.
- Placement-time features must use only information available
  at the prediction time.
- Rolling and historical features still need separate leakage tests.
## Restaurant rolling feature

- Created temporary restaurant grouping keys from coordinates.
- Found 388 restaurant groups among 41,953 coordinate-valid orders.
- Calculated a count of earlier orders in the prior 30 minutes.
- Orders with the same timestamp do not count one another.
- Missing rolling counts: 1,600, due to missing order timestamps.
- Minimum count: 0; median: 0; maximum: 4.
- These counts are a proxy, not a measure of actual kitchen workload.
## Interim DataFrame memory optimisation

- Rows inspected: 41,953.
- Memory before: 34.92 MB.
- Memory after: 7.37 MB.
- Reduction: 78.88%.
- Compared all 34 columns and confirmed their values were preserved.
- The optimised copy was not saved over the interim Parquet file.
- This measurement is DataFrame memory usage, not peak pipeline RAM.
## Delivery-timeline question

The source definition of Time_taken(min) needs confirmation.

Under the assumption that it starts at order placement:
- 1,131 rows have pickup after estimated delivery.
- 747 rows have pickup at estimated delivery.
- 1,600 rows have incomplete timestamps.

Rider-ping generation is on hold until the assumption and handling
of these records are clarified. Existing delay labels are preliminary
and depend on the duration definition.
## Latest data and quality checks

- Interim orders: 41,953 rows.
- Preliminary synthetic prep logs: 41,953 rows.
- Preliminary synthetic restaurants: 388 rows.
- All orders matched a prep-log row and a restaurant key.
- Cleaned interim weather: 569 missing values; no remaining
  `conditions ` prefixes.
- Validation found no missing or duplicate order IDs, invalid
  coordinates under the approximate bounding-box check,
  pickup-before-order timestamps, or invalid non-missing SLA labels.
- 1,600 orders have missing placement timestamps.
- Latest full test run: 99 passed.
- Ruff lint and format checks passed.
- Strict mypy passed for 24 source files.

### Limitations and open questions

- Prep logs and restaurant attributes are synthetic; restaurant keys
  are based on coordinates and are not verified identities.
- SLA labels use synthetic promised ETAs and remain provisional until
  the origin of `Time_taken(min)` is confirmed.
## Preliminary validation baselines

The following results use chronological training and validation splits.
They are provisional because the meaning of `Time_taken(min)` is
unconfirmed and promised ETAs are synthetic. The test split was not
evaluated for these baseline results.

| Model | Validation MAE (min) | Validation RMSE (min) |
|---|---:|---:|
| Zero-delay prediction | 15.41 | 18.60 |
| Linear regression | 6.90 | 8.60 |
| LightGBM regression | 6.32 | 7.92 |

| Classifier | Average precision | F1 at 0.5 threshold |
|---|---:|---:|
| Logistic regression | 0.1454 | 0.0000 |
| LightGBM classifier | 0.1293 | 0.1045 |

Validation breach prevalence was 1.67%. Classification thresholds
have not been optimised, and probability calibration has not been
evaluated. These are not final test results.
## Preliminary PyTorch experiments

Both runs used the chronological training and validation splits.
Labels remain provisional, and neither model was saved.

| Validation metric | Unweighted | Positive-class weighted |
|---|---:|---:|
| MAE (min) | 7.30 | 7.34 |
| RMSE (min) | 9.15 | 9.22 |
| Average precision | 0.0546 | 0.0521 |
| F1 at threshold 0.5 | 0.0000 | 0.0845 |
| Predicted breaches | 0 | 2,021 |

For the weighted model at threshold 0.5, precision was 0.0445
and recall was 0.8182. Scores have not been calibrated. The
test split was not evaluated in these experiments.

The strongest regression baseline so far was LightGBM, with
validation MAE 6.32 min and RMSE 7.92 min. The highest
classification average precision so far was logistic regression
at 0.1454.

## Week 1 status summary for final submission

This section summarises the current evidence. Earlier sections are
historical progress notes and may describe steps that were incomplete
at the time. Mentor gate-check and sign-off are not confirmed.

### Five data insights

1. The raw dataset contains 45,593 rows and 20 columns across 44 dates.
2. The approximate coordinate check retained 41,953 rows, including
   431 sign corrections. The bounding box is not an exact India boundary.
3. The median straight-line restaurant-to-customer distance was 9.19 km;
   this is not a road-route distance.
4. Of 40,839 orders with preliminary labels, 539 were SLA breaches.
   Promised ETAs are synthetic, and the source duration's starting
   point remains unconfirmed.
5. The source dates do not cover the June-September monsoon period;
   monsoon performance cannot be established from these dates.

### Cleaning, splits and memory

The raw CSV was kept unchanged. Coordinate-valid orders were divided
by whole dates into train, validation and test groups, with missing
order timestamps kept separate. The report above records the counts.

A 41,953-row interim DataFrame used 34.92 MB before optimisation and
7.37 MB afterwards, a 78.88% reduction. This was a DataFrame memory
measurement, not peak pipeline memory.

### Leakage precautions and remaining verification

The chronological splits have no overlapping dates. Historical rolling
counts use earlier timestamps and exclude orders at the same timestamp.
Actual delivery duration is a target input, not a placement-time feature.

A complete end-to-end feature-provenance audit remains open. Synthetic
preparation logs and other information unavailable at placement time
must not be treated as valid placement-time features without proof of
their availability. The source duration definition is also unresolved.

### Outstanding Week 1 evidence

- Confirm the final six-table outputs, their schemas and reproducibility.
- Confirm support-ticket generation and its requirements.
- Verify the final EDA notebook, plots and leakage tests.
- Record the mentor's gate-check outcome when available.

The preliminary baselines and model experiments above are validation
results, not an independent final test evaluation.

## Synthetic ticket verification - previous version

- Previous file, now backed up as data/processed/support_tickets_before_v2.parquet.
- The file contains 5,933 fictional tickets and 10 columns.
- Ticket IDs are unique and non-missing; order IDs are non-missing.
- All 5,933 tickets link to distinct IDs in the interim orders file.
- All checked ticket times are after their synthetic promised ETA.
- All recorded credit amounts are zero; 2,382 CSAT values are missing.
- The support-ticket test file reported 7 passed.

These checks do not verify actual delivery times, the full six-table
package, reproducibility, or all ticket-generation requirements.

## Prep and restaurant verification

- The preliminary restaurant table contains 388 rows; restaurant keys are unique.
- All interim orders match a restaurant key.
- The prep table contains 41,953 rows; prep order IDs are unique and linked.
- All 1,600 missing acceptance times correspond to missing source placement times.
- Of rows with a known pickup time, 1,237 food-ready times are missing.
- No acceptance-before-placement or food-ready-after-pickup cases were found.

PRD column names and meanings still require reconciliation. Food-ready
imputation remains to be verified. These are synthetic records and are
not necessarily available at order-placement prediction time.


## Synthetic ticket verification - current version

- Current file: data/processed/support_tickets_synthetic.parquet.
- The promoted synthetic dataset contains 5,934 tickets.
- Regeneration with seed 42 matched the candidate exactly in this environment.
- Ticket IDs were unique; all ticket order IDs linked to interim orders.
- Recorded credit amounts were all zero.
- Checked ticket times and displayed elapsed minutes agreed.
- Ten focused ticket tests, Ruff and strict mypy passed.
- Messages use 150 combinations of reusable phrases, fictional dish and
  elapsed-minute slots, and seeded typo injection.

The old file is backed up locally. These checks do not verify actual
delivery times, real customer behaviour, or the complete six-table package.

## Provisional rider-ping verification

- The fictional rider-ping file contains 883,879 rows.
- Pings link to 38,475 interim orders; 3,478 have no pings.
- Checked timestamps fall between pickup and estimated delivery,
  and recorded speeds are between 0 and 80 km/h.
- The generator tests passed: 5 tests, Ruff and strict mypy.

Estimated delivery assumes the source duration starts at order
placement. That assumption is unverified. These are synthetic
straight-line paths, not real GPS or placement-time features.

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
