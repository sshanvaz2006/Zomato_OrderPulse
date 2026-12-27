# Preliminary local data-link check

A manual read-only check of the local development tables found:

- 41,953 orders: zero duplicate order IDs.
- 388 restaurants: zero duplicate restaurant keys.
- 41,953 prep rows: zero duplicate prep order IDs.
- Orders to restaurants: zero missing or unmatched keys.
- Prep logs, rider pings and tickets to orders: zero missing or unmatched keys.
- Orders without a prep row: zero.

The check used the local preliminary files. It does not establish complete
PRD schema compliance, source redistribution rights, timeline correctness,
prediction-time availability or synthetic-data realism. A reproducible
clean rebuild and broader contract validation remain open.
