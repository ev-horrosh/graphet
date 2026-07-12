"""Declarative node models for workflow specs."""

from __future__ import annotations


from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class StepNodeSpec(BaseModel):
    """Call a registered function and follow the next explicit edge."""

    type: Literal["step"]
    function: str
    retries: int = 0
    timeout: float | None = None


class RouteNodeSpec(BaseModel):
    """Choose the next node by resolving a selector against runtime context."""

    type: Literal["route"]
    selector: str
    routes: dict[str, str]
    fallback: str | None = None


class DraftCritiqueReviseSpec(BaseModel):
    """Loop node that drafts, critiques, and revises until approved."""

    type: Literal["draft_critique_revise"]
    draft: str
    critique: str
    revise: str
    max_iters: int = Field(default=2, ge=1, le=10)
    on_fail: str | None = None


class ExtractValidateRepairSpec(BaseModel):
    """Loop node that extracts data, validates it, and repairs failures."""

    model_config = ConfigDict(populate_by_name=True)

    type: Literal["extract_validate_repair"]
    extract: str
    validate_fn: str = Field(alias="validate")
    repair: str
    max_iters: int = Field(default=2, ge=1, le=10)
    on_fail: str | None = None


class SequentialLoopStepSpec(BaseModel):
    """A single step within a sequential loop."""

    name: str
    function: str


class SequentialLoopSpec(BaseModel):
    """Loop node that runs arbitrary steps with a configurable check index."""

    type: Literal["sequential_loop"]
    steps: list[SequentialLoopStepSpec]
    check: int = Field(ge=0)
    max_iters: int = Field(default=2, ge=1, le=100)
    on_fail: str | None = None


class OrchestratorWorkerSpec(BaseModel):
    """Node that dynamically plans subtasks, dispatches parallel workers, and merges results."""

    type: Literal["orchestrator_worker"]
    orchestrator: str
    worker: str
    synthesizer: str | None = None
    max_workers: int = Field(default=5, ge=1, le=100)
    on_fail: str | None = None


class HumanGateSpec(BaseModel):
    """Pause execution for human approval or rejection."""

    type: Literal["human_gate"]
    approve_to: str
    reject_to: str | None = None


class SpreadNodeSpec(BaseModel):
    """Fan out execution into named branches that later rejoin."""

    type: Literal["spread"]
    branches: dict[str, str]
    join_to: str


class JoinNodeSpec(BaseModel):
    """Reduce branch results back into the main workflow state."""

    type: Literal["join"]
    branches: list[str]
    reducer: str
    policy: Literal["all_required"] = "all_required"
    on_fail: str | None = None


class SubflowSpec(BaseModel):
    """Embed a compiled child flow as a node inside this workflow.

    Either reference a pre-compiled child flow by name (``child_flow``) or
    define the child inline (``child_flow_spec``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["subflow"]
    child_flow: str = ""
    child_flow_spec: dict | None = None
    state_mapper: str | None = None


NodeSpec = Annotated[
    StepNodeSpec
    | RouteNodeSpec
    | DraftCritiqueReviseSpec
    | ExtractValidateRepairSpec
    | SequentialLoopSpec
    | OrchestratorWorkerSpec
    | HumanGateSpec
    | SpreadNodeSpec
    | JoinNodeSpec
    | SubflowSpec,
    Field(discriminator="type"),
]
"""Discriminated union of all supported declarative workflow node specs."""
