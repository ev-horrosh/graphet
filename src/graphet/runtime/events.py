"""Event records emitted during workflow execution."""

from __future__ import annotations


from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypeAlias

EventPayload: TypeAlias = dict[str, Any]


@dataclass(slots=True)
class RuntimeEvent:
    """Single persisted runtime event.

    Attributes:
        seq: Monotonic event sequence number within the run.
        ts: UTC ISO-8601 timestamp.
        type: Event type string such as ``node.started``.
        run_id: Parent workflow run identifier.
        node: Optional node name associated with the event.
        payload: Event-specific structured data.
    """

    seq: int
    ts: str
    type: str
    run_id: str
    node: str | None
    payload: EventPayload

    @classmethod
    def create(
        cls,
        seq: int,
        event_type: str,
        run_id: str,
        payload: EventPayload,
        node: str | None = None,
    ) -> "RuntimeEvent":
        """Create a runtime event with the current UTC timestamp."""

        return cls(
            seq=seq,
            ts=datetime.now(timezone.utc).isoformat(),
            type=event_type,
            run_id=run_id,
            node=node,
            payload=payload,
        )
