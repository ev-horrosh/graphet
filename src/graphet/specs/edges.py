"""Declarative edge models for workflow specs."""

from __future__ import annotations


from pydantic import BaseModel, Field


class EdgeSpec(BaseModel):
    """Directed edge in a declarative workflow spec.

    Attributes:
        from_: Source node name. Serialized as ``from`` in YAML/JSON.
        to: Destination node name.
    """

    from_: str = Field(alias="from")
    to: str
