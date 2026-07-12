"""Orchestrator-worker runtime node for dynamic task decomposition."""

from __future__ import annotations


import asyncio
from dataclasses import dataclass
from typing import Any

from graphet.context import RuntimeStepContext
from graphet.runtime.helpers import maybe_await, single_next


@dataclass
class Subtask:
    """A single unit of work produced by the orchestrator."""

    id: str
    description: str
    context: dict | None = None
    tools: list[str] | None = None


@dataclass
class WorkerResult:
    """The result of executing one subtask."""

    subtask_id: str
    output: Any = None
    error: str | None = None


async def run_orchestrator_worker_node(
    *,
    persistence: Any,
    flow: object,
    node: object,
    ctx: RuntimeStepContext,
    run: object,
) -> tuple[object | None, str]:
    """Execute an orchestrator-worker node.

    1. Calls the orchestrator to produce a list of subtasks.
    2. Dispatches workers in parallel (capped by max_workers).
    3. Optionally runs a synthesizer on the collected results.
    """

    orchestrator_fn = node.metadata["orchestrator"]
    worker_fn = node.metadata["worker"]
    synthesizer_fn = node.metadata.get("synthesizer")
    max_workers = node.metadata.get("max_workers", 5)
    on_fail = node.metadata.get("on_fail")

    await persistence.write_event(run, event_type="orchestrator.started",
        payload={}, node=node.name)

    # Orchestrate
    plan = await maybe_await(orchestrator_fn(ctx))
    await persistence.write_event(run, event_type="orchestrator.plan",
        payload={"subtasks": [{"id": s.id, "description": s.description} for s in plan]},
        node=node.name)

    # Dispatch workers (parallel, semaphore-capped)
    semaphore = asyncio.Semaphore(max_workers)

    async def run_worker(subtask: Subtask) -> WorkerResult:
        async with semaphore:
            await persistence.write_event(run, event_type="orchestrator.worker.started",
                payload={"subtask_id": subtask.id, "description": subtask.description},
                node=node.name)
            try:
                output = await maybe_await(worker_fn(ctx, subtask))
                await persistence.write_event(run, event_type="orchestrator.worker.finished",
                    payload={"subtask_id": subtask.id}, node=node.name)
                return WorkerResult(subtask_id=subtask.id, output=output)
            except Exception as exc:
                await persistence.write_event(run, event_type="orchestrator.worker.failed",
                    payload={"subtask_id": subtask.id, "error": str(exc)},
                    node=node.name)
                return WorkerResult(subtask_id=subtask.id, output=None, error=str(exc))

    results = await asyncio.gather(*[run_worker(s) for s in plan])

    # Synthesize
    if synthesizer_fn:
        final = await maybe_await(synthesizer_fn(ctx, results))
    else:
        final = results
        ctx.state.worker_results = results  # type: ignore[union-attr]

    # Handle failures
    failures = [r for r in results if r.error]
    if failures and on_fail:
        await persistence.write_event(run, event_type="orchestrator.failed",
            payload={"failures": len(failures), "on_fail": on_fail}, node=node.name)
        return final, on_fail

    await persistence.write_event(run, event_type="orchestrator.finished",
        payload={"subtasks": len(plan), "failures": len(failures)}, node=node.name)
    return final, single_next(flow, node.name)
