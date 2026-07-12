"""Subflow (flow composition) runtime node.

Embeds one ``LLMFlow`` as a node inside another. The child flow runs with
isolated state and its own persistence under ``subflows/<node_name>/``.
After completion, child state fields are shallow-merged back into the parent.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

from pydantic import BaseModel

from graphet.context import RuntimeStepContext
from graphet.persistence.file import FilePersistence
from graphet.runtime.helpers import single_next


async def run_subflow_node(
    *,
    persistence: Any,
    flow: Any,
    node: Any,
    ctx: RuntimeStepContext,
    run: Any,
    execute_session: Any,
) -> object | None:
    """Execute a subflow node.

    1. Creates fresh child state from the child flow's state type.
    2. Optionally seeds it via a state mapper from parent context.
    3. Runs the child flow in a nested persistence directory.
    4. Merges child state fields back into the parent state.
    """

    child_flow = node.metadata["child_flow"]
    state_mapper = node.metadata.get("state_mapper")

    child_state = child_flow.state_type()

    if state_mapper:
        await state_mapper(ctx, child_state)

    child_persistence = FilePersistence(
        base_dir=run.run_dir / "subflows" / node.name
    )
    child_run = await child_persistence.start_run(
        workflow_name=f"{run.workflow_name}.{node.name}",
        spec=child_flow.describe(),
        input_data=ctx.inputs,
    )
    await child_persistence.save_state(child_run, child_state)

    result = await execute_session(
        flow=child_flow,
        run=child_run,
        state=child_state,
        input=ctx.inputs,
        deps=ctx.deps,
        start_node=single_next(child_flow, "start"),
    )

    _merge_state(ctx.state, child_state)

    return result


def _merge_state(parent: Any, child: Any) -> None:
    """Shallow-merge child state fields into parent state.

    Iterates child fields and sets them on the parent when the parent
    has a matching attribute name.
    """

    if isinstance(parent, BaseModel) and isinstance(child, BaseModel):
        child_data = child.model_dump()
        for key in child_data:
            if hasattr(parent, key):
                setattr(parent, key, child_data[key])
    elif _is_dataclass_instance(parent) and _is_dataclass_instance(child):
        for field in fields(child):
            if hasattr(parent, field.name):
                setattr(parent, field.name, getattr(child, field.name))
    elif isinstance(parent, dict) and isinstance(child, dict):
        for key in child:
            if key in parent:
                parent[key] = child[key]


def _is_dataclass_instance(obj: Any) -> bool:
    """Return True if obj is a dataclass instance (not a class)."""
    return is_dataclass(obj) and not isinstance(obj, type)
