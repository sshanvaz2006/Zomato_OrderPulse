# Six-table local candidate: development check

A raw-to-candidate rebuild was compared with an earlier local bundle.
All six tables and the supporting order-ID mapping matched exactly as
Pandas data; the manifests also matched.

| Table | Rows |
|---|---:|
| Orders | 41,953 |
| Restaurants | 388 |
| Prep logs | 41,953 |
| Rider pings | 883,879 |
| Support tickets | 5,934 |
| Fictional policy clauses | 48 |

Selected fresh-read checks passed for order, restaurant, prep, ping,
ticket and customer links; fictional value bounds; and policy embeddings.
The original source IDs and placement timestamps were preserved.

The mapping retained 40,353 prior candidate IDs and added 1,600 IDs using
source dates only. Those 1,600 orders still lack placement times. The
mapping is fictional and must be preserved: rebuilding from a changed
source set can renumber IDs.

## Limitations

The comparison used the same source and environment. It was not a fresh
installation. The fictional policy table and embeddings were reused, not
independently regenerated. Customer IDs, order values and supporting records
are synthetic; policies are not mentor-approved.

The source duration definition, placement-time feature availability and
redistribution terms remain unverified. The package still has PRD schema
gaps, including canonical restaurant and zone fields. No model-performance
evaluation was performed by this rebuild.
