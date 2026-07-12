"""Helpers for human-gate workflow pauses and resumes."""

from __future__ import annotations


from typing import Any, Awaitable, Callable, TypeAlias

from graphet.context import RuntimeStepContext
from graphet.runtime.helpers import hydrate_type

SessionExecutor: TypeAlias = Callable[..., Awaitable[object | None]]


class HumanGatePause(Exception):
    """Signal that workflow execution paused at a human-gate node."""

    def __init__(self, node_name: str) -> None:
        super().__init__(f"Human gate {node_name!r} is waiting for review")
        self.node_name = node_name


async def run_human_gate_node(
    *,
    persistence: Any,
    node: object,
    ctx: RuntimeStepContext,
    run: object,
) -> tuple[object | None, str]:
    """Persist human-gate state and raise a pause signal."""

    approve_to = node.metadata["approve_to"]
    reject_to = node.metadata.get("reject_to")
    await persistence.save_human_gate_artifact(
        run,
        node.name,
        approve_to=approve_to,
        reject_to=reject_to,
        state=ctx.state,
    )
    await persistence.write_event(
        run,
        event_type="human_gate.waiting",
        payload={"approve_to": approve_to, "reject_to": reject_to, "status": "waiting"},
        node=node.name,
    )
    raise HumanGatePause(node.name)


async def resume_human_gate(
    *,
    persistence: Any,
    flow: object,
    run_id: str,
    node_name: str,
    decision: str,
    edited_state: dict[str, Any] | None,
    deps: object | None,
    execute_session: SessionExecutor,
) -> object | None:
    """Resume a paused run from a human-gate decision."""

    run = await persistence.load_run_by_id(flow.name, run_id)
    gate_payload = await persistence.read_human_gate_artifact(run, node_name)
    if not _is_valid_gate_payload(gate_payload):
        raise RuntimeError(f"Invalid human gate artifact for {node_name!r}")
    if gate_payload.get("status") != "waiting":
        raise RuntimeError(f"Human gate {node_name!r} is not waiting")

    input_payload = await persistence.read_input(run)
    state_payload = edited_state if edited_state is not None else await persistence.read_state(run)
    input_data = hydrate_type(flow.input_type, input_payload)
    state = hydrate_type(flow.state_type, state_payload)

    if edited_state is not None:
        await persistence.write_event(
            run,
            event_type="human_gate.edited",
            payload={"fields": sorted(edited_state)},
            node=node_name,
        )

    if decision == "approve":
        next_node = gate_payload["approve_to"]
        event_type = "human_gate.approved"
        status = "approved"
    elif decision == "reject":
        next_node = gate_payload.get("reject_to")
        if not next_node:
            raise RuntimeError(f"Human gate {node_name!r} cannot reject without reject_to")
        event_type = "human_gate.rejected"
        status = "rejected"
    else:
        raise ValueError("decision must be 'approve' or 'reject'")

    await persistence.save_human_gate_artifact(
        run,
        node_name,
        approve_to=gate_payload["approve_to"],
        reject_to=gate_payload.get("reject_to"),
        state=state,
        status=status,
        decision=decision,
    )
    await persistence.write_event(
        run,
        event_type=event_type,
        payload={"decision": decision, "next_node": next_node},
        node=node_name,
    )
    await persistence.write_event(
        run,
        event_type="workflow.resumed",
        payload={"node": node_name, "decision": decision},
    )
    return await execute_session(
        flow=flow,
        run=run,
        state=state,
        input=input_data,
        deps=deps,
        start_node=next_node,
    )


def _is_valid_gate_payload(payload: object) -> bool:
    """Return whether persisted gate JSON has the required shape."""

    if not isinstance(payload, dict):
        return False
    approve_to = payload.get("approve_to")
    status = payload.get("status")
    return isinstance(approve_to, str) and isinstance(status, str)
