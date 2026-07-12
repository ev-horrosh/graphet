"""Top-level declarative workflow spec models."""

from __future__ import annotations


from pydantic import BaseModel, Field

from graphet.specs.edges import EdgeSpec
from graphet.specs.nodes import NodeSpec


class WorkflowSpec(BaseModel):
    """Declarative workflow definition consumed by :class:`WorkflowCompiler`.

    Attributes:
        name: Human-readable workflow name.
        version: Schema version for the workflow document.
        state_model: Registered state model name.
        input_model: Optional registered input model name.
        output_model: Optional registered output model name.
        deps_model: Optional registered dependency model name.
        nodes: Node specs keyed by workflow node name.
        edges: Directed edges connecting the declared nodes.
    """

    name: str
    version: int = 1
    state_model: str
    input_model: str | None = None
    output_model: str | None = None
    deps_model: str | None = None
    nodes: dict[str, NodeSpec]
    edges: list[EdgeSpec] = Field(default_factory=list)
