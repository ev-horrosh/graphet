"""Workflow execution engine for graphet runtime graphs."""

from __future__ import annotations


import asyncio
from collections.abc import Callable
from typing import Any, Protocol, TypeAlias

from graphet.context import RuntimeStepContext
from graphet.node import FlowNode
from graphet.persistence.base import PersistenceBackend
from graphet.runtime.helpers import branch_next, hydrate_type, maybe_await, resolve_selector, single_next
from graphet.runtime.human_gates import HumanGatePause, resume_human_gate, run_human_gate_node
from graphet.runtime.loops import (
    run_draft_critique_revise_node,
    run_extract_validate_repair_node,
    run_sequential_loop_node,
)
from graphet.runtime.orchestrator import run_orchestrator_worker_node
from graphet.runtime.spreads import run_join_node, run_spread_node
from graphet.runtime.subflows import run_subflow_node

RouteInfo: TypeAlias = dict[str, object]
PendingJoinResults: TypeAlias = dict[str, list[dict[str, Any]]]


class FlowLike(Protocol):
    """Minimal flow interface required by the runtime engine."""

    name: str
    state_type: object
    nodes: dict[str, FlowNode]

    def describe(self) -> dict[str, object]: ...
    def next_nodes(self, source: str) -> list[str]: ...


class WorkflowEngine:
    """Execute compiled flows and persist run artifacts.

    The engine owns the main runtime loop, event emission, state snapshots, and
    branch/human-gate resume behavior.
    """

    def __init__(self, persistence: PersistenceBackend) -> None:
        """Initialize the engine with a persistence backend."""

        self.persistence = persistence
        self._last_run: Any | None = None
        self._before_node_hooks: list[Callable[..., object]] = []
        self._after_node_hooks: list[Callable[..., object]] = []
        self._before_step_hooks: list[Callable[..., object]] = []
        self._after_step_hooks: list[Callable[..., object]] = []

    def before_node(self, fn: Callable[..., object]) -> Callable[..., object]:
        """Register a hook that runs before every node execution."""
        self._before_node_hooks.append(fn)
        return fn

    def after_node(self, fn: Callable[..., object]) -> Callable[..., object]:
        """Register a hook that runs after every node execution."""
        self._after_node_hooks.append(fn)
        return fn

    def before_step(self, fn: Callable[..., object]) -> Callable[..., object]:
        """Register a hook that runs before every step node execution."""
        self._before_step_hooks.append(fn)
        return fn

    def after_step(self, fn: Callable[..., object]) -> Callable[..., object]:
        """Register a hook that runs after every step node execution."""
        self._after_step_hooks.append(fn)
        return fn

    async def _run_hooks(
        self,
        hooks: list[Callable[..., object]],
        *args: object,
    ) -> None:
        """Execute a list of hooks sequentially."""
        for hook in hooks:
            await maybe_await(hook(*args))

    async def run(
        self,
        flow: FlowLike,
        input: object | None = None,
        deps: object | None = None,
        initial_state: object | None = None,
    ) -> object | None:
        """Run a workflow from its ``start`` node.

        Args:
            flow: Compiled flow to execute.
            input: Optional workflow input payload.
            deps: Optional dependency container passed to step callables.
            initial_state: Pre-seeded state to use instead of creating a fresh
                instance. Useful for testing and resume scenarios.

        Returns:
            The workflow output, or ``None`` if execution paused at a human gate.
        """

        run = await self.persistence.start_run(
            workflow_name=flow.name,
            spec=flow.describe(),
            input_data=input,
        )
        self._last_run = run
        await self.persistence.write_event(
            run,
            event_type="workflow.started",
            payload={"workflow": flow.name},
        )

        state = (
            initial_state
            if initial_state is not None
            else (flow.state_type() if isinstance(flow.state_type, type) else None)
        )
        await self.persistence.save_state(run, state)
        return await self._execute_session(
            flow=flow,
            run=run,
            state=state,
            input=input,
            deps=deps,
            start_node=single_next(flow, "start"),
        )

    async def resume_human_gate(
        self,
        flow: FlowLike,
        run_id: str,
        *,
        node_name: str,
        decision: str,
        edited_state: dict[str, Any] | None = None,
        deps: object | None = None,
    ) -> object | None:
        """Resume a previously paused human-gate node.

        Args:
            flow: Flow being resumed.
            run_id: Run identifier.
            node_name: Human-gate node being resumed.
            decision: Human decision string consumed by the runtime helper.
            edited_state: Optional replacement state payload before resuming.
            deps: Optional dependencies for the resumed execution.

        Returns:
            The workflow output, or ``None`` if execution pauses again.
        """

        return await resume_human_gate(
            persistence=self.persistence,
            flow=flow,
            run_id=run_id,
            node_name=node_name,
            decision=decision,
            edited_state=edited_state,
            deps=deps,
            execute_session=self._execute_session,
        )

    async def resume(
        self,
        flow: FlowLike,
        run_id: str,
        deps: object | None = None,
    ) -> object | None:
        """Resume a previously crashed workflow from its last checkpoint.

        Args:
            flow: Flow definition to resume.
            run_id: Run identifier.
            deps: Optional dependency container passed to step callables.

        Returns:
            The workflow output, or ``None`` if execution pauses at a human gate.
        """

        run = await self.persistence.load_run_by_id(flow.name, run_id)
        checkpoint = await self.persistence.load_checkpoint(run)
        if checkpoint is None:
            raise RuntimeError(f"No checkpoint found for run {run_id!r}")
        if checkpoint["status"] == "completed":
            raise RuntimeError(f"Run {run_id!r} already completed")

        last_node = checkpoint.get("last_node")
        next_nodes = flow.next_nodes(last_node) if last_node else []
        if not next_nodes:
            if last_node == "start" or last_node is None:
                next_nodes = [single_next(flow, "start")]
            else:
                raise RuntimeError(f"Node {last_node!r} has no outgoing edges")
        start_node = next_nodes[0]

        checkpoint_status = checkpoint.get("status", "running")
        if checkpoint_status == "pre_execution" and last_node and last_node in flow.nodes:
            if flow.nodes[last_node].metadata.get("idempotent"):
                after_next = flow.next_nodes(last_node)
                if after_next:
                    start_node = after_next[0]

        input_payload = await self.persistence.read_input(run)
        state_payload = await self.persistence.read_state(run)
        input_data = hydrate_type(flow.input_type, input_payload)
        state = hydrate_type(flow.state_type, state_payload)

        await self.persistence.write_event(
            run,
            event_type="workflow.resumed_after_crash",
            payload={"from_node": last_node, "to_node": start_node},
        )

        return await self._execute_session(
            flow=flow,
            run=run,
            state=state,
            input=input_data,
            deps=deps,
            start_node=start_node,
        )

    async def _execute_session(
        self,
        flow: FlowLike,
        run: object,
        state: object,
        input: object,
        deps: object,
        start_node: str,
    ) -> object | None:
        """Execute a workflow session from a concrete start node."""

        try:
            result = await self._execute_flow(flow=flow, state=state, input=input, deps=deps, run=run, start_node=start_node)
            await self.persistence.save_state(run, state)
            if result is not None:
                await self.persistence.save_output(run, result)
            await self.persistence.mark_completed(run)
            await self.persistence.write_event(
                run,
                event_type="workflow.finished",
                payload={"status": "success"},
            )
            return result
        except HumanGatePause as pause:
            await self.persistence.save_state(run, state, node=pause.node_name)
            await self.persistence.write_event(
                run,
                event_type="workflow.waiting",
                payload={"node": pause.node_name, "status": "waiting"},
            )
            return None
        except Exception as exc:
            await self.persistence.write_event(
                run,
                event_type="workflow.failed",
                payload={"error": str(exc)},
            )
            raise

    async def _execute_flow(
        self,
        flow: FlowLike,
        state: object,
        input: object,
        deps: object,
        run: object,
        start_node: str,
    ) -> object | None:
        """Execute nodes until the flow reaches ``end``."""

        current = start_node
        result: object | None = None
        steps_guard = 0
        pending_join_results: PendingJoinResults = {}

        while current != "end":
            steps_guard += 1
            if steps_guard > 10_000:
                raise RuntimeError("Workflow exceeded safety step limit")

            node = flow.nodes[current]
            ctx = RuntimeStepContext(state=state, deps=deps, inputs=input, flow=flow, node_name=current)
            await self.persistence.write_event(run, event_type="node.started", payload={"type": node.type}, node=current)
            await self._run_hooks(self._before_node_hooks, ctx, node)

            if node.type == "step":
                result, next_node = await self._run_step_node(flow, node, ctx, run)
            elif node.type == "route":
                result, next_node, route_info = self._run_route_node(node, ctx)
                await self.persistence.write_event(
                    run,
                    event_type="route.selected",
                    payload=route_info,
                    node=current,
                )
            elif node.type == "draft_critique_revise":
                result, next_node = await self._run_draft_critique_revise_node(flow, node, ctx, run)
            elif node.type == "extract_validate_repair":
                result, next_node = await self._run_extract_validate_repair_node(flow, node, ctx, run)
            elif node.type == "sequential_loop":
                result, next_node = await run_sequential_loop_node(
                    persistence=self.persistence, flow=flow, node=node, ctx=ctx, run=run)
            elif node.type == "orchestrator_worker":
                result, next_node = await run_orchestrator_worker_node(
                    persistence=self.persistence, flow=flow, node=node, ctx=ctx, run=run)
            elif node.type == "subflow":
                result = await run_subflow_node(
                    persistence=self.persistence, flow=flow, node=node, ctx=ctx,
                    run=run, execute_session=self._execute_session)
                next_node = single_next(flow, node.name)
            elif node.type == "human_gate":
                result, next_node = await self._run_human_gate_node(node, ctx, run)
            elif node.type == "spread":
                result, next_node = await self._run_spread_node(flow, node, state, input, deps, run, pending_join_results)
            elif node.type == "join":
                result, next_node = await self._run_join_node(flow, node, ctx, run, pending_join_results)
            else:
                raise NotImplementedError(f"Unsupported runtime node type: {node.type}")

            await self._run_hooks(self._after_node_hooks, ctx, node, result)
            await self.persistence.save_state(run, state, node=current)
            await self.persistence.save_checkpoint(run, current)
            await self.persistence.write_event(run, event_type="node.finished", payload={"type": node.type}, node=current)
            current = next_node

        return result

    async def _run_step_node(
        self,
        flow: FlowLike,
        node: FlowNode,
        ctx: RuntimeStepContext,
        run: object,
    ) -> tuple[object | None, str]:
        """Execute a single step node and resolve its next node.

        Supports retries and timeout via node metadata:
        - ``retries``: number of additional attempts on failure (0 = no retry)
        - ``timeout``: optional per-attempt timeout in seconds
        """

        if node.metadata.get("idempotent"):
            await self.persistence.save_checkpoint(run, node.name, pre_execution=True)

        retries = node.metadata.get("retries", 0)
        timeout = node.metadata.get("timeout")

        last_exc: Exception | None = None
        for attempt in range(1 + retries):
            try:
                await self._run_hooks(self._before_step_hooks, ctx, node)
                if timeout is not None:
                    result = await asyncio.wait_for(
                        maybe_await(node.callable(ctx)), timeout=timeout
                    )
                else:
                    result = await maybe_await(node.callable(ctx))
                await self._run_hooks(self._after_step_hooks, ctx, node, result, None)
                if attempt > 0:
                    await self.persistence.write_event(
                        run,
                        event_type="step.retried",
                        payload={"attempt": attempt + 1, "retries": retries},
                        node=node.name,
                    )
                next_node = single_next(flow, node.name)
                return result, next_node
            except asyncio.TimeoutError:
                last_exc = TimeoutError(
                    f"Step {node.name!r} timed out after {timeout}s"
                )
                await self._run_hooks(self._after_step_hooks, ctx, node, None, last_exc)
                if attempt < retries:
                    await self.persistence.write_event(
                        run,
                        event_type="step.retry",
                        payload={
                            "attempt": attempt + 1,
                            "reason": "timeout",
                            "retries": retries,
                        },
                        node=node.name,
                    )
                continue
            except Exception as exc:
                last_exc = exc
                await self._run_hooks(self._after_step_hooks, ctx, node, None, last_exc)
                if attempt < retries:
                    await self.persistence.write_event(
                        run,
                        event_type="step.retry",
                        payload={
                            "attempt": attempt + 1,
                            "reason": str(exc),
                            "retries": retries,
                        },
                        node=node.name,
                    )
                continue

        raise last_exc  # type: ignore[misc]

    def _run_route_node(self, node: FlowNode, ctx: RuntimeStepContext) -> tuple[None, str, RouteInfo]:
        """Resolve a route node into the next node name and audit payload."""

        selector = node.metadata["selector"]
        if not isinstance(selector, str):
            raise TypeError(f"Route node {node.name!r} selector must be a string")

        routes = node.metadata["routes"]
        if not isinstance(routes, dict):
            raise TypeError(f"Route node {node.name!r} routes must be a mapping")

        selector_value = resolve_selector(ctx, selector)
        next_node = routes.get(str(selector_value))
        if next_node is None:
            fallback = node.metadata.get("fallback")
            if fallback is not None and not isinstance(fallback, str):
                raise TypeError(f"Route node {node.name!r} fallback must be a string when provided")
            next_node = fallback
        if next_node is None:
            raise RuntimeError(
                f"Route node {node.name!r} had no target for selector value {selector_value!r} and no fallback"
            )
        return None, next_node, {
            "selector": selector,
            "value": selector_value,
            "selected": next_node,
            "available_routes": sorted(routes),
        }

    async def _run_draft_critique_revise_node(
        self,
        flow: FlowLike,
        node: FlowNode,
        ctx: RuntimeStepContext,
        run: object,
    ) -> tuple[object | None, str]:
        """Execute the draft/critique/revise helper for one node."""

        return await run_draft_critique_revise_node(
            persistence=self.persistence,
            flow=flow,
            node=node,
            ctx=ctx,
            run=run,
        )

    async def _run_extract_validate_repair_node(
        self,
        flow: FlowLike,
        node: FlowNode,
        ctx: RuntimeStepContext,
        run: object,
    ) -> tuple[object | None, str]:
        """Execute the extract/validate/repair helper for one node."""

        return await run_extract_validate_repair_node(
            persistence=self.persistence,
            flow=flow,
            node=node,
            ctx=ctx,
            run=run,
        )

    async def _run_human_gate_node(
        self,
        node: FlowNode,
        ctx: RuntimeStepContext,
        run: object,
    ) -> tuple[object | None, str]:
        """Execute a human-gate helper for one node."""

        return await run_human_gate_node(
            persistence=self.persistence,
            node=node,
            ctx=ctx,
            run=run,
        )

    async def _run_spread_node(
        self,
        flow: FlowLike,
        node: FlowNode,
        state: object,
        input: object,
        deps: object,
        run: object,
        pending_join_results: PendingJoinResults,
    ) -> tuple[None, str]:
        """Execute a spread helper and collect branch results."""

        return await run_spread_node(
            persistence=self.persistence,
            flow=flow,
            node=node,
            state=state,
            input=input,
            deps=deps,
            run=run,
            pending_join_results=pending_join_results,
            execute_branch=self._execute_branch,
        )

    async def _run_join_node(
        self,
        flow: FlowLike,
        node: FlowNode,
        ctx: RuntimeStepContext,
        run: object,
        pending_join_results: PendingJoinResults,
    ) -> tuple[object | None, str]:
        """Execute a join helper and reduce branch results."""

        return await run_join_node(
            persistence=self.persistence,
            flow=flow,
            node=node,
            ctx=ctx,
            run=run,
            pending_join_results=pending_join_results,
        )

    async def _execute_branch(
        self,
        flow: FlowLike,
        start_node: str,
        join_to: str,
        state: object,
        input: object,
        deps: object,
        run: object,
    ) -> object | None:
        """Execute a single spread branch until it reaches its join node."""

        current = start_node
        result: object | None = None
        steps_guard = 0
        while current not in {"end", join_to}:
            steps_guard += 1
            if steps_guard > 10_000:
                raise RuntimeError("Branch exceeded safety step limit")
            node = flow.nodes[current]
            ctx = RuntimeStepContext(state=state, deps=deps, inputs=input, flow=flow, node_name=current)
            await self._run_hooks(self._before_node_hooks, ctx, node)
            if node.type == "step":
                result = await maybe_await(node.callable(ctx))
                current = branch_next(flow, current, join_to)
            elif node.type == "route":
                _, current, _ = self._run_route_node(node, ctx)
            elif node.type == "draft_critique_revise":
                result, current = await self._run_draft_critique_revise_node(flow, node, ctx, run)
            elif node.type == "extract_validate_repair":
                result, current = await self._run_extract_validate_repair_node(flow, node, ctx, run)
            elif node.type == "sequential_loop":
                result, current = await run_sequential_loop_node(
                    persistence=self.persistence, flow=flow, node=node, ctx=ctx, run=run)
            elif node.type == "orchestrator_worker":
                result, current = await run_orchestrator_worker_node(
                    persistence=self.persistence, flow=flow, node=node, ctx=ctx, run=run)
            elif node.type == "subflow":
                result = await run_subflow_node(
                    persistence=self.persistence, flow=flow, node=node, ctx=ctx,
                    run=run, execute_session=self._execute_session)
                current = branch_next(flow, node.name, join_to)
            else:
                raise NotImplementedError(f"Unsupported branch runtime node type: {node.type}")
            await self._run_hooks(self._after_node_hooks, ctx, node, result)
        return result
