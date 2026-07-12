"""Lightweight structural records used by the flow builder and runtime."""

from __future__ import annotations


from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class FlowNode:
    """Registered workflow node definition.

    Attributes:
        name: Unique node name within the flow.
        type: Runtime node type such as ``step`` or ``route``.
        raw: Underlying graph-builder node, when applicable.
        function_name: Original Python callable name for step-backed nodes.
        callable: Python callable executed by the runtime for step-like nodes.
        metadata: Additional node-specific configuration persisted in the flow.
    """

    name: str
    type: str
    raw: Any = None
    function_name: str | None = None
    callable: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FlowEdge:
    """Directed edge between two nodes in a workflow graph."""

    source: str
    destination: str
    label: str | None = None
