"""Per-resolution tool-call budget."""

from threading import Lock


class ToolCallLimitExceeded(RuntimeError):
    """Raised when a resolution has no tool calls remaining."""


class ToolBudget:
    """Count attempted tool calls for one resolution."""

    def __init__(self, max_calls: int = 6) -> None:
        """Create a budget no larger than the PRD's six-call limit."""
        if type(max_calls) is not int or not 1 <= max_calls <= 6:
            raise ValueError("max_calls must be an integer between 1 and 6")

        self._max_calls = max_calls
        self._used = 0
        self._lock = Lock()

    def claim(self) -> int:
        """Reserve one attempted call or raise if the budget is exhausted."""
        with self._lock:
            if self._used >= self._max_calls:
                raise ToolCallLimitExceeded("Tool-call limit reached")

            self._used += 1
            return self._used

    @property
    def used(self) -> int:
        """Return the number of calls already reserved."""
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        """Return the number of calls still available."""
        with self._lock:
            return self._max_calls - self._used
