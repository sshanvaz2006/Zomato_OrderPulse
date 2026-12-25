"""Metrics for evaluating ranked policy retrieval."""


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 3,
) -> float:
    """Return the fraction of relevant IDs retrieved in the first k results."""
    if k < 1:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("At least one relevant ID is required")

    found = set(retrieved_ids[:k]) & relevant_ids
    return len(found) / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""
    if not relevant_ids:
        raise ValueError("At least one relevant ID is required")

    for rank, clause_id in enumerate(retrieved_ids, start=1):
        if clause_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_retrieval_metrics(
    cases: list[tuple[list[str], set[str]]],
    k: int = 3,
) -> tuple[float, float]:
    """Return mean Recall@k and mean reciprocal rank across cases."""
    if not cases:
        raise ValueError("At least one evaluation case is required")

    recalls = [recall_at_k(retrieved, relevant, k) for retrieved, relevant in cases]
    ranks = [reciprocal_rank(retrieved, relevant) for retrieved, relevant in cases]

    return sum(recalls) / len(recalls), sum(ranks) / len(ranks)


def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 3,
) -> float:
    """Return 1 if any relevant ID occurs in the first k results, else 0."""
    if k < 1:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("At least one relevant ID is required")

    return float(bool(set(retrieved_ids[:k]) & relevant_ids))


def mean_hit_at_k(
    cases: list[tuple[list[str], set[str]]],
    k: int = 3,
) -> float:
    """Return the fraction of cases with a relevant ID in the first k."""
    if not cases:
        raise ValueError("At least one evaluation case is required")

    hits = [hit_at_k(retrieved, relevant, k) for retrieved, relevant in cases]
    return sum(hits) / len(hits)
