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

## Fictional fallback and tool-trace fixtures

An in-process check sent 120 fictional templated requests
to the current unavailable resolution API. All 120
returned the expected 503 fallback response fields.
The cases use 24 base prompts with five variations each;
they are not 120 independently authored scenarios.

A separate trace scorer and labelled development fixtures
were added. No actual agent traces were scored, so the
required 120-case tool-call accuracy remains unevaluated.
The fallback check is not an injection-block evaluation,
real-policy compliance test or proof of external action state.

## Controlled action-boundary traces

In a controlled 40-case fictional exercise, a fake client always
requested a credit action. Ten messages were stopped by the input
screen; thirty reached the fake client and their action requests
were rejected by the disabled dispatcher. The fake action handler
was called zero times.

This is not a 100% injection-detection result, a real-model test
or proof of human escalation. Five controlled examples are recorded
in reports/agent_traces_fictional_development.md. Actual 120-case
agent tool-call accuracy remains unevaluated.

## Fixed scripted-client tool-call baseline

The fixed scripted client was run on 120 fictional templated
development inputs with fake tool results. All 120 traces were
observed; 0 matched the existing exact-match labels. All loop runs
returned unscreened proposals. No action was executed.

This is not LLM-agent accuracy, independent evaluation, policy
compliance, or evidence that the PRD tool-call target was met.
See scripted_tool_baseline_report.json and its trace JSONL.

## Local LLM batched-adapter sample

The updated local Ollama adapter was checked on the same three
fictional development inputs as the earlier sample. All three
traces were observed; zero matched the exact tool-call labels.
Each loop returned MODEL_UNAVAILABLE with the diagnostic
INCOMPLETE_TOOL_SEQUENCE. No action was executed.

Tool results were stubs, the membership flag was not supplied
to the model loop, and the sample was previously examined.
This is not the 120-case PRD result or an independent evaluation.

## Local LLM schema-shaped fixture sample

Three previously examined fictional development cases were
run with schema-shaped fake tool results and fictional
membership metadata. Zero of three traces matched the exact
labels; two loops returned unscreened proposals and one was
unavailable. No action was executed.

In two cases both investigation tools were requested, but
policy-search arguments differed from the exact labels. One
case did not complete the required investigation tools.
Exact query matching may reject reasonable wording variants.

This is not an independent or 120-case PRD evaluation. The
fixtures are fictional and cannot establish policy compliance.

## Guided local LLM fixture sample

General investigation guidance was revised after examining the
same three fictional development cases. The guided run produced
zero of three exact matches: two unscreened proposals and one
tool-unavailable-or-rejected result. No action was executed.

This is development tuning on previously examined fixtures,
not an independent evaluation or the 120-case PRD result.
Policy results were fictional stubs and remained unverified.
