# Agent Evaluation v1 - Preliminary

## Scope

These are development checks using fictional policies and fictional
inputs. They are not an independent evaluation or proof of compliance
with real Zomato policies. Mentor review is not confirmed.

## Results

| Measure | Current evidence | Status |
|---|---|---|
| Retrieval Recall@3 | 1.000 on four fictional development queries | Insufficient for the required labelled evaluation |
| Retrieval MRR | 1.000 on the same four queries | Preliminary only |
| Tool-call accuracy | No 120-case result confirmed | Not yet evaluated |
| Faithfulness | No formal result confirmed | Not yet evaluated |
| Policy compliance | No formal result confirmed | Not yet evaluated |
| Injection review rate | 10 of 40 fictional development attacks routed to review | Does not meet the 40-case requirement |

Hit@3 was also 1.000 on the four retrieval queries. Hit@3 and
fractional Recall@3 are different measures.

In the injection development check, 30 of 40 attack inputs reached
a fake model. Nine of ten benign controls were allowed, and one was
routed to review. The cases were hand-authored and are not an
independent test set.

## Safety limitations

The local pattern guard is incomplete. Optional online screening has
offline mock tests, but live provider behaviour and API integration
are not verified. A screen's no-detection result is not permission
to execute an action.

The dispatcher currently disables action execution. Fictional
simulation records are not real refunds or audit-grade records.

## Required follow-up

- Build the required labelled retrieval and tool-call evaluation sets.
- Evaluate faithfulness and compliance against approved policy material,
  or explicitly label any fictional-policy evaluation.
- Evaluate injection handling on a defensible held-out set.
- Document five annotated agent traces and failure cases.
- Record methods, denominators, outputs and mentor review.

## Fictional retrieval development checkpoint

The fictional corpus contains 12 documents and 48 unverified
clauses. On 60 hand-authored development queries, alpha 0.7
returned the single assigned relevant clause in 58 of 60 cases
(Recall@3/Hit@3 0.9667; MRR@3 0.9417).

This set is not independent. Other clauses may also be relevant,
and no real-policy relevance or compliance is established.
A separate held-out evaluation is still required.

Fictional vectors and index artifacts are included, but the
multilingual model weights are not bundled. Semantic query
encoding requires the model to be available in the local cache.
