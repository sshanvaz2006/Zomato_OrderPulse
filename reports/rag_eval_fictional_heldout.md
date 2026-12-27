# Fictional Retrieval: Held-Out Query Check

## Scope

Twelve fictional queries were authored after the corpus and development
evaluation were known. They were not independently authored. Alpha 0.7 was
selected using the earlier development set and held fixed for this check.

The policy clauses are fictional and unverified. Each query has one assigned
relevant clause; other clauses may also be relevant. This small set does not
establish real-policy relevance, policy compliance or production readiness.

## Results

- Queries: 12
- Assigned-clause Hit@3: 1.0000
- MRR@3: 0.7917
- Embedding model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Query SHA-256: `5c97d90b38c79466897986297d53c2fbdf800c2438cb73419df12a68e78b8fda`
- Clause SHA-256: `3ed0d0d31b8a7d0efc73b190ec889c0d78279e8e5d0098901e277e9ba925191d`

All assigned clauses appeared in the top three. These results should not be
used to tune the retriever or change labels after inspection. A larger,
independently authored and relevance-reviewed evaluation remains necessary.

Per-query rankings are in `eval_sets/rag_results_fictional_heldout.json`.
The query set is in `eval_sets/rag_queries_fictional_heldout.jsonl`.
