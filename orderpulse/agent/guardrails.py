"""Initial, fail-closed checks for proposed agent decisions."""

from dataclasses import dataclass

from orderpulse.agent.schemas import ResolutionDecision


@dataclass(frozen=True)
class InitialCheckResult:
    """Result of preliminary checks; not permission to execute an action."""

    passes_initial_checks: bool
    reason: str


def check_decision(
    decision: ResolutionDecision,
    retrieved_clause_ids: set[str],
) -> InitialCheckResult:
    """Check citations and credit consistency without executing anything.

    retrieved_clause_ids must come from trusted retrieval results, not
    from the customer's message or an unverified model response.
    """
    cited_ids = tuple(decision.policy_clauses)

    if not cited_ids:
        return InitialCheckResult(False, "No policy clauses cited")

    if not set(cited_ids).issubset(retrieved_clause_ids):
        return InitialCheckResult(False, "Cited clause was not retrieved")

    # No credit is approved until verified policies and further checks exist.
    if decision.action == "ISSUE_CREDIT":
        return InitialCheckResult(
            False,
            "Credit requires verified policy checks and human escalation",
        )

    if decision.credit_inr != 0:
        return InitialCheckResult(
            False,
            "Non-credit actions must not include a credit amount",
        )

    return InitialCheckResult(True, "Initial checks passed")
