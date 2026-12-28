# Preliminary data rebuild guide

## Limitations

This is a development rebuild, not a complete PRD package. The source
duration definition and placement-time feature availability are unverified.
Supporting tables are synthetic; policy clauses are fictional.

The raw Kaggle CSV is not included. Obtain it separately and review its
terms before redistributing it or derived artifacts.

## Setup

Use a separate clean clone or extraction. Some generators overwrite their
outputs. Install dependencies using README.md and place the source CSV at
data/raw/orders_base.csv. Keep the original source unchanged.

## Build

From the clean project root, run these commands one at a time. Stop if a
command reports an error or missing input.

    .\.venv\Scripts\python.exe -m scripts.build_interim
    .\.venv\Scripts\python.exe -m scripts.build_restaurants
    .\.venv\Scripts\python.exe -m scripts.build_prep_logs
    .\.venv\Scripts\python.exe -m scripts.generate_rider_pings
    .\.venv\Scripts\python.exe -m scripts.generate_support_tickets

The last two generators refuse to overwrite existing output files.

## Observed local outputs

- Orders: orders_interim.parquet — 41,953 rows.
- Restaurants: restaurants_preliminary.parquet — 388 rows.
- Prep logs: prep_logs.parquet — 41,953 rows.
- Rider pings: rider_pings_synthetic.parquet — 883,879 rows.
- Support tickets: support_tickets_synthetic.parquet — 5,934 rows.
- Fictional embedded policy clauses: 48 rows; tracked separately.

These counts are observations, not guarantees for another source or
environment. The five order-derived Parquet files were not Git-tracked.

## Known gaps

Orders retain source names such as ID and lack some PRD fields, including
customer_id and order_value_inr. Restaurant and prep-log keys use preliminary
names. Renaming alone does not establish contract compatibility. A clean
rebuild and full schema and referential-integrity checks remain open.

## One-command local candidate rebuild

With the separately obtained CSV at data/raw/orders_base.csv and
the bundled fictional policy artifacts present, run from the
project root using a NEW output directory:

    .\.venv\Scripts\python.exe -m scripts.rebuild_six_table_candidate --output-dir "$env:TEMP\OrderPulseCandidate_New"

The command does not overwrite an existing output directory.
It produces a local provisional bundle, not a complete PRD package.
Preserve the generated ID mapping: rebuilding from a changed source
set may assign different IDs. Do not redistribute source-derived
files until their terms have been clarified.
