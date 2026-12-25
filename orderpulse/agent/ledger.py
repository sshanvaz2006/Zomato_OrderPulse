"""In-memory simulated escalation ledger.

This is not a wallet, payment system or durable audit log.
"""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from uuid import uuid4

from orderpulse.agent.fallback import FallbackReason, FallbackResolution


@dataclass(frozen=True)
class SimulatedEscalation:
    """An immutable in-memory escalation record."""

    simulation_id: str
    request_id: str
    reason: FallbackReason
    created_at_utc: datetime


class SimulationLedger:
    """Keep idempotent simulated escalation records in memory."""

    def __init__(self) -> None:
        """Start an empty ledger."""
        self._lock = Lock()
        self._records: dict[str, SimulatedEscalation] = {}

    def record_escalation(
        self,
        request_id: str,
        fallback: FallbackResolution,
    ) -> SimulatedEscalation:
        """Record an escalation once per request ID.

        Request IDs must be non-sensitive identifiers, not customer data.
        """
        if re.fullmatch(r"[A-Za-z0-9._:-]{1,80}", request_id) is None:
            raise ValueError("Invalid request ID")

        if fallback.action != "ESCALATE" or fallback.credit_inr != 0:
            raise ValueError("Only zero-credit escalations can be recorded")

        with self._lock:
            existing = self._records.get(request_id)

            if existing is not None:
                if existing.reason != fallback.reason:
                    raise ValueError("Request ID already used for another reason")
                return existing

            record = SimulatedEscalation(
                simulation_id=f"SIM-{uuid4().hex}",
                request_id=request_id,
                reason=fallback.reason,
                created_at_utc=datetime.now(UTC),
            )
            self._records[request_id] = record
            return record

    def entries(self) -> tuple[SimulatedEscalation, ...]:
        """Return an immutable snapshot of the recorded events."""
        with self._lock:
            return tuple(self._records.values())
