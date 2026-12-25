"""Tests for the per-resolution tool-call budget."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from orderpulse.agent.budget import ToolBudget, ToolCallLimitExceeded


def test_allows_six_calls() -> None:
    budget = ToolBudget()

    assert [budget.claim() for _ in range(6)] == [1, 2, 3, 4, 5, 6]
    assert budget.used == 6
    assert budget.remaining == 0


def test_blocks_seventh_call() -> None:
    budget = ToolBudget()

    for _ in range(6):
        budget.claim()

    with pytest.raises(ToolCallLimitExceeded):
        budget.claim()

    assert budget.used == 6


def test_supports_a_smaller_limit() -> None:
    budget = ToolBudget(max_calls=2)

    budget.claim()
    assert budget.remaining == 1

    budget.claim()
    with pytest.raises(ToolCallLimitExceeded):
        budget.claim()


def test_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="between 1 and 6"):
        ToolBudget(max_calls=0)

    with pytest.raises(ValueError, match="between 1 and 6"):
        ToolBudget(max_calls=7)


def test_budgets_are_independent() -> None:
    first = ToolBudget()
    second = ToolBudget()

    first.claim()

    assert first.used == 1
    assert second.used == 0


def test_concurrent_claims_do_not_exceed_limit() -> None:
    budget = ToolBudget()

    def attempt() -> bool:
        try:
            budget.claim()
            return True
        except ToolCallLimitExceeded:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: attempt(), range(20)))

    assert sum(results) == 6
    assert budget.used == 6
