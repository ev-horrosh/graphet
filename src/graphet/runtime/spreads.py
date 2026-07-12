"""Helpers for spread/join runtime nodes."""

from __future__ import annotations


import asyncio
import copy
from typing import Any, Awaitable, Callable, TypeAlias

from graphet.context import RuntimeStepContext
from graphet.persistence.file import RunContext
from graphet.runtime.helpers import maybe_await, single_next

BranchResult: TypeAlias = dict[str, Any]
PendingJoinResults: TypeAlias = dict[str, list[BranchResult]]
BranchExecutor: TypeAlias = Callable[..., Awaitable[object | None]]


async def run_spread_node(
    *,
    persistence: Any,
    flow: object,
    node: object,
    state: object,
    input: object,
    deps: object,
    run: RunContext,
    pending_join_results: PendingJoinResults,
    execute_branch: BranchExecutor,
) -> tuple[None, str]:
    """Execute all spread branches concurrently and store their results."""

    join_to = node.metadata["join_to"]
    branches = node.metadata["branches"]
    await persistence.write_event(
        run,
        event_type="spread.started",
        payload={"join_to": join_to, "branches": sorted(branches)},
        node=node.name,
    )
    try:
        branch_results = await asyncio.gather(
            *[
                _run_spread_branch(
                    persistence=persistence,
                    flow=flow,
                    branch_name=branch_name,
                    branch_start=branch_start,
                    join_to=join_to,
                    state=state,
                    input=input,
                    deps=deps,
                    run=run,
                    spread_node_name=node.name,
                    execute_branch=execute_branch,
                )
                for branch_name, branch_start in branches.items()
            ]
        )
    except Exception as exc:
        await persistence.write_event(
            run,
            event_type="spread.failed",
            payload={
                "join_to": join_to,
                "branches": sorted(branches),
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
            node=node.name,
        )
        raise
    pending_join_results[join_to] = branch_results
    await persistence.write_event(
        run,
        event_type="spread.finished",
        payload={"join_to": join_to, "branches": sorted(branches)},
        node=node.name,
    )
    return None, join_to


async def _run_spread_branch(
    *,
    persistence: Any,
    flow: object,
    branch_name: str,
    branch_start: str,
    join_to: str,
    state: object,
    input: object,
    deps: object,
    run: RunContext,
    spread_node_name: str,
    execute_branch: BranchExecutor,
) -> BranchResult:
    """Execute one spread branch against an isolated copy of workflow state."""

    branch_state = copy.deepcopy(state)
    await persistence.write_event(
        run,
        event_type="spread.branch.started",
        payload={"branch": branch_name, "start": branch_start},
        node=spread_node_name,
    )
    try:
        branch_result = await execute_branch(flow, branch_start, join_to, branch_state, input, deps, run)
    except Exception as exc:
        await persistence.write_event(
            run,
            event_type="spread.branch.failed",
            payload={
                "branch": branch_name,
                "start": branch_start,
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
            node=spread_node_name,
        )
        raise
    await persistence.save_branch_artifacts(
        run,
        branch_name,
        join_to=join_to,
        start=branch_start,
        state=branch_state,
        output=branch_result,
    )
    await persistence.write_event(
        run,
        event_type="spread.branch.finished",
        payload={"branch": branch_name, "start": branch_start},
        node=spread_node_name,
    )
    return {
        "branch": branch_name,
        "start": branch_start,
        "state": branch_state,
        "result": branch_result,
    }


async def run_join_node(
    *,
    persistence: Any,
    flow: object,
    node: object,
    ctx: RuntimeStepContext,
    run: RunContext,
    pending_join_results: PendingJoinResults,
) -> tuple[object | None, str]:
    """Execute a join reducer against previously collected branch results."""

    branch_results = pending_join_results.get(node.name)
    if branch_results is None:
        raise RuntimeError(f"Join node {node.name!r} had no pending branch results")
    reducer = node.metadata["reducer"]
    await persistence.write_event(
        run,
        event_type="join.started",
        payload={"branches": node.metadata["branches"], "policy": node.metadata["policy"]},
        node=node.name,
    )
    try:
        reducer_result = await maybe_await(reducer(ctx, branch_results))
    except Exception as exc:
        await persistence.write_event(
            run,
            event_type="join.failed",
            payload={
                "branches": node.metadata["branches"],
                "policy": node.metadata["policy"],
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
            node=node.name,
        )
        raise
    pending_join_results.pop(node.name, None)
    await persistence.write_event(
        run,
        event_type="join.finished",
        payload={"branches": node.metadata["branches"], "policy": node.metadata["policy"]},
        node=node.name,
    )
    return reducer_result, single_next(flow, node.name)
