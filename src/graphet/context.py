"""Runtime context objects passed into graphet step callables."""

from __future__ import annotations


from dataclasses import dataclass
from typing import Any

@dataclass(slots=True)
class RuntimeStepContext:
    """Runtime data exposed to workflow step and helper callables.

    Attributes:
        state: Mutable workflow state for the current run.
        deps: Optional dependency container passed to the engine.
        inputs: Optional workflow input payload.
        flow: Flow definition currently being executed.
        node_name: Name of the node being executed.
    """

    state: Any
    deps: Any = None
    inputs: Any = None
    flow: Any = None
    node_name: str | None = None


__all__ = ["RuntimeStepContext"]
