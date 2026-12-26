# Fictional Retrieval Evaluation - Development Only

## Scope

This evaluates a fictional, unverified 48-clause corpus using
60 hand-authored fictional development queries. It is not an
independent evaluation and does not establish real-policy quality.

Each query has one assigned relevant clause. Other clauses may
also be relevant but are not credited by these labels.

The same set is used to compare alpha values; selecting an alpha
on it would require a separate held-out evaluation.

## Results

| Alpha | Recall@3 / Hit@3 | MRR@3 |
|---:|---:|---:|
| 0.0 | 0.9500 | 0.9139 |
| 0.5 | 0.9667 | 0.9333 |
| 0.7 | 0.9667 | 0.9417 |
| 1.0 | 0.8000 | 0.7278 |

Recall@3 equals Hit@3 here because each query has one labelled
relevant clause. MRR is truncated at rank 3.

## Follow-up

- Review labels and add all genuinely relevant clauses.
- Evaluate a separate held-out set after selecting alpha.
- Obtain approved mentor policies before evaluating real-policy
  relevance or compliance.
- Do not use retrieval results alone to authorize actions.
