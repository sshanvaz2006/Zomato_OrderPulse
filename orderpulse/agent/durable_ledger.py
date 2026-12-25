"""SQLite-backed simulated escalation records.

This is not a payment system or a real support-ticket system.
"""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from orderpulse.agent.fallback import FallbackResolution


@dataclass(frozen=True)
class DurableEscalation:
    """A stored simulated escalation record."""

    simulation_id: str
    request_id: str
    reason: str
    created_at_utc: str


def _from_row(row: tuple[object, ...]) -> DurableEscalation:
    """Convert a database row to an immutable record."""
    return DurableEscalation(
        simulation_id=str(row[0]),
        request_id=str(row[1]),
        reason=str(row[2]),
        created_at_utc=str(row[3]),
    )


class DurableSimulationLedger:
    """Store idempotent simulated escalation records in SQLite."""

    def __init__(self, database_path: str | Path) -> None:
        """Create the database and its append-only table if needed."""
        self.database_path = Path(database_path)

        if str(database_path) == ":memory:":
            raise ValueError("A file-backed database path is required")

        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        with closing(sqlite3.connect(self.database_path, timeout=10)) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS escalation_events (
                    simulation_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    reason TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS no_escalation_update
                BEFORE UPDATE ON escalation_events
                BEGIN
                    SELECT RAISE(ABORT, 'append-only table');
                END;

                CREATE TRIGGER IF NOT EXISTS no_escalation_delete
                BEFORE DELETE ON escalation_events
                BEGIN
                    SELECT RAISE(ABORT, 'append-only table');
                END;
                """
            )
            db.commit()

    def record_escalation(
        self,
        request_id: str,
        fallback: FallbackResolution,
    ) -> DurableEscalation:
        """Store one zero-credit simulated escalation per request ID.

        Use a non-sensitive request ID. Do not put customer data in it.
        """
        if re.fullmatch(r"[A-Za-z0-9._:-]{1,80}", request_id) is None:
            raise ValueError("Invalid request ID")

        if fallback.action != "ESCALATE" or fallback.credit_inr != 0:
            raise ValueError("Only zero-credit escalations can be recorded")

        with closing(sqlite3.connect(self.database_path, timeout=10)) as db, db:
            # Serialise the check-and-insert operation across connections.
            db.execute("BEGIN IMMEDIATE")

            row = db.execute(
                """
                    SELECT simulation_id, request_id, reason, created_at_utc
                    FROM escalation_events
                    WHERE request_id = ?
                    """,
                (request_id,),
            ).fetchone()

            if row is not None:
                existing = _from_row(row)

                if existing.reason != fallback.reason:
                    raise ValueError("Request ID already used for another reason")

                return existing

            record = DurableEscalation(
                simulation_id=f"SIM-{uuid4().hex}",
                request_id=request_id,
                reason=fallback.reason,
                created_at_utc=datetime.now(UTC).isoformat(),
            )

            db.execute(
                """
                    INSERT INTO escalation_events
                        (simulation_id, request_id, reason, created_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                (
                    record.simulation_id,
                    record.request_id,
                    record.reason,
                    record.created_at_utc,
                ),
            )

            return record

    def entries(self) -> tuple[DurableEscalation, ...]:
        """Return the current records in insertion order."""
        with closing(sqlite3.connect(self.database_path, timeout=10)) as db:
            rows = db.execute(
                """
                SELECT simulation_id, request_id, reason, created_at_utc
                FROM escalation_events
                ORDER BY rowid
                """
            ).fetchall()

        return tuple(_from_row(row) for row in rows)
