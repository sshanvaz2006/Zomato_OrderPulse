"""Interfaces for recording simulated escalation events."""

from typing import Protocol

from orderpulse.agent.fallback import FallbackResolution


class EscalationRecord(Protocol):
    """A record exposing its simulation identifier."""

    @property
    def simulation_id(self) -> str:
        """Return the simulation identifier."""
        ...


class EscalationRecorder(Protocol):
    """An object that can record a simulated escalation."""

    def record_escalation(
        self,
        request_id: str,
        fallback: FallbackResolution,
    ) -> EscalationRecord:
        """Record or retrieve the simulated event."""
        ...
