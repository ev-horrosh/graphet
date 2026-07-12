"""Helpers for iterative loop-style runtime nodes."""

from __future__ import annotations


from typing import Any

from graphet.context import RuntimeStepContext
from graphet.runtime.helpers import is_approved, maybe_await, single_next


async def run_draft_critique_revise_node(
    *,
    persistence: Any,
    flow: object,
    node: object,
    ctx: RuntimeStepContext,
    run: object,
) -> tuple[object | None, str]:
    """Execute a draft/critique/revise loop node."""

    draft_fn = node.metadata["draft"]
    critique_fn = node.metadata["critique"]
    revise_fn = node.metadata["revise"]
    max_iters = node.metadata["max_iters"]
    on_fail = node.metadata.get("on_fail")

    await persistence.write_event(run, event_type="loop.started", payload={"max_iters": max_iters}, node=node.name)
    await persistence.write_event(
        run,
        event_type="loop.draft.started",
        payload={"function": getattr(draft_fn, "__name__", "draft")},
        node=node.name,
    )
    await maybe_await(draft_fn(ctx))
    await persistence.write_event(
        run,
        event_type="loop.draft.finished",
        payload={"function": getattr(draft_fn, "__name__", "draft")},
        node=node.name,
    )

    for iteration in range(1, max_iters + 1):
        await persistence.write_event(
            run,
            event_type="loop.iteration.started",
            payload={"iteration": iteration},
            node=node.name,
        )
        critique_result = await maybe_await(critique_fn(ctx))
        approved = is_approved(critique_result)
        await persistence.write_event(
            run,
            event_type="loop.critique.finished",
            payload={
                "iteration": iteration,
                "function": getattr(critique_fn, "__name__", "critique"),
                "approved": approved,
                "result": critique_result,
            },
            node=node.name,
        )
        await persistence.write_event(
            run,
            event_type="loop.iteration.finished",
            payload={"iteration": iteration, "approved": approved},
            node=node.name,
        )
        if approved:
            await persistence.write_event(run, event_type="loop.finished", payload={"iterations": iteration}, node=node.name)
            return None, single_next(flow, node.name)
        if iteration < max_iters:
            await persistence.write_event(
                run,
                event_type="loop.revise.started",
                payload={"iteration": iteration, "function": getattr(revise_fn, "__name__", "revise")},
                node=node.name,
            )
            await maybe_await(revise_fn(ctx))
            await persistence.write_event(
                run,
                event_type="loop.revise.finished",
                payload={"iteration": iteration, "function": getattr(revise_fn, "__name__", "revise")},
                node=node.name,
            )

    await persistence.write_event(run, event_type="loop.max_iters_exceeded", payload={"max_iters": max_iters}, node=node.name)
    if on_fail is not None:
        return None, on_fail
    raise RuntimeError(f"Loop node {node.name!r} exceeded max_iters={max_iters}")


async def run_extract_validate_repair_node(
    *,
    persistence: Any,
    flow: object,
    node: object,
    ctx: RuntimeStepContext,
    run: object,
) -> tuple[object | None, str]:
    """Execute an extract/validate/repair loop node."""

    extract_fn = node.metadata["extract"]
    validate_fn = node.metadata["validate"]
    repair_fn = node.metadata["repair"]
    max_iters = node.metadata["max_iters"]
    on_fail = node.metadata.get("on_fail")

    await persistence.write_event(
        run,
        event_type="extract_validate_repair.started",
        payload={"max_iters": max_iters},
        node=node.name,
    )
    await persistence.write_event(
        run,
        event_type="extract_validate_repair.extract.started",
        payload={"function": getattr(extract_fn, "__name__", "extract")},
        node=node.name,
    )
    await maybe_await(extract_fn(ctx))
    await persistence.write_event(
        run,
        event_type="extract_validate_repair.extract.finished",
        payload={"function": getattr(extract_fn, "__name__", "extract")},
        node=node.name,
    )

    for iteration in range(1, max_iters + 1):
        validation_result = await maybe_await(validate_fn(ctx))
        approved = is_approved(validation_result)
        await persistence.write_event(
            run,
            event_type="extract_validate_repair.validation.finished",
            payload={
                "iteration": iteration,
                "function": getattr(validate_fn, "__name__", "validate"),
                "approved": approved,
                "result": validation_result,
            },
            node=node.name,
        )
        if approved:
            await persistence.write_event(
                run,
                event_type="extract_validate_repair.finished",
                payload={"iterations": iteration},
                node=node.name,
            )
            return None, single_next(flow, node.name)
        if iteration < max_iters:
            await persistence.write_event(
                run,
                event_type="extract_validate_repair.repair.started",
                payload={"iteration": iteration, "function": getattr(repair_fn, "__name__", "repair")},
                node=node.name,
            )
            await maybe_await(repair_fn(ctx))
            await persistence.write_event(
                run,
                event_type="extract_validate_repair.repair.finished",
                payload={"iteration": iteration, "function": getattr(repair_fn, "__name__", "repair")},
                node=node.name,
            )

    await persistence.write_event(
        run,
        event_type="extract_validate_repair.max_iters_exceeded",
        payload={"max_iters": max_iters},
        node=node.name,
    )
    if on_fail is not None:
        return None, on_fail
    raise RuntimeError(f"Extract/validate/repair node {node.name!r} exceeded max_iters={max_iters}")


async def run_sequential_loop_node(
    *,
    persistence: Any,
    flow: object,
    node: object,
    ctx: RuntimeStepContext,
    run: object,
) -> tuple[object | None, str]:
    """Execute a sequential loop with arbitrary steps and a check index."""

    steps = node.metadata["steps"]
    check_idx = node.metadata["check"]
    max_iters = node.metadata["max_iters"]
    on_fail = node.metadata.get("on_fail")

    await persistence.write_event(run, event_type="sequential_loop.started",
        payload={"steps": [s["name"] for s in steps], "check": check_idx, "max_iters": max_iters},
        node=node.name)

    # Pre-check steps (run once)
    for i in range(check_idx):
        await persistence.write_event(run, event_type="sequential_loop.step.started",
            payload={"step": steps[i]["name"]}, node=node.name)
        await maybe_await(steps[i]["fn"](ctx))
        await persistence.write_event(run, event_type="sequential_loop.step.finished",
            payload={"step": steps[i]["name"]}, node=node.name)

    # Iteration cycle
    for iteration in range(1, max_iters + 1):
        await persistence.write_event(run, event_type="sequential_loop.iteration.started",
            payload={"iteration": iteration}, node=node.name)

        check_result = await maybe_await(steps[check_idx]["fn"](ctx))
        approved = is_approved(check_result)

        await persistence.write_event(run, event_type="sequential_loop.check.finished",
            payload={"iteration": iteration, "step": steps[check_idx]["name"],
                     "approved": approved, "result": check_result},
            node=node.name)

        if approved:
            await persistence.write_event(run, event_type="sequential_loop.finished",
                payload={"iterations": iteration}, node=node.name)
            return None, single_next(flow, node.name)

        if iteration < max_iters:
            for i in range(check_idx + 1, len(steps)):
                await persistence.write_event(run, event_type="sequential_loop.step.started",
                    payload={"step": steps[i]["name"], "iteration": iteration}, node=node.name)
                await maybe_await(steps[i]["fn"](ctx))
                await persistence.write_event(run, event_type="sequential_loop.step.finished",
                    payload={"step": steps[i]["name"], "iteration": iteration}, node=node.name)

        await persistence.write_event(run, event_type="sequential_loop.iteration.finished",
            payload={"iteration": iteration, "approved": approved}, node=node.name)

    # Max iters exceeded
    await persistence.write_event(run, event_type="sequential_loop.max_iters_exceeded",
        payload={"max_iters": max_iters}, node=node.name)
    if on_fail is not None:
        return None, on_fail
    raise RuntimeError(f"Sequential loop node {node.name!r} exceeded max_iters={max_iters}")
