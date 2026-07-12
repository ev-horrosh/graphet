"""Imperative workflow builder for graphet.

This module exposes :class:`LLMFlow`, the main user-facing API for constructing
workflow graphs in Python before compiling or executing them.
"""

from __future__ import annotations


from collections.abc import Callable
from pathlib import Path
from typing import TypedDict, TypeAlias

import yaml

from pydantic_graph import Graph, GraphBuilder

from graphet.node import FlowEdge, FlowNode

FlowCallable: TypeAlias = Callable[..., object]
SerializableMetadata: TypeAlias = dict[str, object]
FlowDescription: TypeAlias = dict[str, object]


class StepDef(TypedDict):
    """A single step in a sequential loop."""

    name: str
    fn: FlowCallable


def _callable_name(value: object) -> str:
    """Return the ``__name__`` of a callable, or repr for anything else."""
    if callable(value):
        return getattr(value, "__name__", repr(value))
    return str(value)


class LLMFlow:
    """Build an graphet workflow graph imperatively in Python.

    A flow collects registered step callables, higher-level runtime nodes, and
    directed edges between them. The resulting graph can be introspected via
    :meth:`describe` or converted to a ``pydantic_graph`` graph with
    :meth:`build`.
    """

    def __init__(
        self,
        name: str,
        state_type: type,
        input_type: type | None = None,
        output_type: type | None = None,
        deps_type: type | None = None,
    ) -> None:
        """Initialize a new flow definition.

        Args:
            name: Workflow name used in graph metadata and persisted run output.
            state_type: Mutable state model instantiated for each run.
            input_type: Optional input model type accepted by the workflow.
            output_type: Optional output model type produced by the workflow.
            deps_type: Optional dependency container type passed at runtime.
        """

        self.name = name
        self.state_type = state_type
        self.input_type = input_type
        self.output_type = output_type
        self.deps_type = deps_type
        self.builder = GraphBuilder(
            name=name,
            state_type=state_type,
            input_type=input_type,
            output_type=output_type,
            deps_type=deps_type,
        )
        self.nodes: dict[str, FlowNode] = {}
        self.edges: list[FlowEdge] = []
        self._graph_nodes: dict[str, object] = {
            "start": self.builder.start_node,
            "end": self.builder.end_node,
        }

    def step(
        self,
        name: str | None = None,
        label: str | None = None,
        idempotent: bool = False,
        retries: int = 0,
        timeout: float | None = None,
    ) -> Callable[[FlowCallable], FlowCallable]:
        """Register a callable as a step node.

        Args:
            name: Optional explicit node name. Defaults to the function name.
            label: Optional human-readable label for graph visualization.
            idempotent: When True, the step may be skipped on resume if a
                pre-execution checkpoint exists, allowing safe re-entrance.
            retries: Number of additional attempts on failure (0 = no retry).
            timeout: Optional timeout in seconds for each attempt.

        Returns:
            A decorator that records the wrapped callable as a ``step`` node.

        Example:
            ```python
            @flow.step()
            async def classify(ctx):
                ctx.state.intent = "sales"

            @flow.step(retries=3, timeout=30.0)
            async def call_llm(ctx):
                ...
            ```
        """

        def decorator(fn: FlowCallable) -> FlowCallable:
            node_name = name or fn.__name__
            raw_step = self.builder.step(fn, node_id=node_name, label=label)
            metadata: dict[str, object] = {}
            if idempotent:
                metadata["idempotent"] = True
            if retries:
                metadata["retries"] = retries
            if timeout is not None:
                metadata["timeout"] = timeout
            self.nodes[node_name] = FlowNode(
                name=node_name,
                type="step",
                raw=raw_step,
                function_name=fn.__name__,
                callable=fn,
                metadata=metadata,
            )
            self._graph_nodes[node_name] = raw_step
            return fn

        return decorator

    def route(
        self,
        name: str,
        selector: str,
        routes: dict[str, str],
        fallback: str | None = None,
    ) -> None:
        """Register a route node that selects the next node from state/input.

        Args:
            name: Node name.
            selector: Dotted path resolved at runtime, such as ``state.intent``.
            routes: Mapping of selector values to destination node names.
            fallback: Optional destination used when the selector misses.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="route",
            metadata={
                "selector": selector,
                "routes": dict(routes),
                "fallback": fallback,
            },
        )

    def loop(
        self,
        name: str,
        type: str,
        draft: FlowCallable,
        critique: FlowCallable,
        revise: FlowCallable,
        max_iters: int = 2,
        on_fail: str | None = None,
    ) -> None:
        """Register a loop-style runtime node.

        Args:
            name: Node name.
            type: Runtime loop implementation name, such as
                ``draft_critique_revise``.
            draft: Callable that produces the initial candidate output.
            critique: Callable that evaluates the current candidate.
            revise: Callable that improves the candidate after critique.
            max_iters: Maximum critique/revise iterations before failing.
            on_fail: Optional destination when the loop does not converge.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type=type,
            metadata={
                "draft": draft,
                "critique": critique,
                "revise": revise,
                "max_iters": max_iters,
                "on_fail": on_fail,
            },
        )

    def sequential_loop(
        self,
        name: str,
        steps: list[StepDef],
        check: int,
        max_iters: int = 2,
        on_fail: str | None = None,
    ) -> None:
        """Register a sequential loop with arbitrary steps and a check index.

        The loop runs ``steps[0..check-1]`` once, then iterates:
        ``steps[check]`` (validation check), if approved → exit,
        ``steps[check+1..]`` (post-check), repeat.

        Args:
            name: Node name.
            steps: Ordered list of step definitions.
            check: Index of the validation/check step.
            max_iters: Maximum iterations before falling back.
            on_fail: Optional destination when max_iters exceeded.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="sequential_loop",
            metadata={
                "steps": list(steps),
                "check": check,
                "max_iters": max_iters,
                "on_fail": on_fail,
            },
        )

    def orchestrator_worker(
        self,
        name: str,
        orchestrator: FlowCallable,
        worker: FlowCallable,
        synthesizer: FlowCallable | None = None,
        max_workers: int = 5,
        on_fail: str | None = None,
    ) -> None:
        """Register an orchestrator-worker node.

        The orchestrator produces a list of subtasks, which are then executed
        in parallel by workers, and the results are optionally synthesised.

        Args:
            name: Node name.
            orchestrator: Async or sync callable ``(ctx) -> list[Subtask]``.
            worker: Async or sync callable ``(ctx, subtask) -> Any``.
            synthesizer: Optional callable ``(ctx, list[WorkerResult]) -> Any``.
            max_workers: Maximum parallel workers.
            on_fail: Optional destination when any worker fails.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="orchestrator_worker",
            metadata={
                "orchestrator": orchestrator,
                "worker": worker,
                "synthesizer": synthesizer,
                "max_workers": max_workers,
                "on_fail": on_fail,
            },
        )

    def extract_validate_repair(
        self,
        name: str,
        extract: FlowCallable,
        validate: FlowCallable,
        repair: FlowCallable,
        max_iters: int = 2,
        on_fail: str | None = None,
    ) -> None:
        """Register an extract/validate/repair loop node.

        Args:
            name: Node name.
            extract: Callable that extracts or derives candidate data.
            validate: Callable that checks whether the candidate is acceptable.
            repair: Callable that repairs invalid candidate data.
            max_iters: Maximum validation/repair iterations before failing.
            on_fail: Optional destination when validation never succeeds.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="extract_validate_repair",
            metadata={
                "extract": extract,
                "validate": validate,
                "repair": repair,
                "max_iters": max_iters,
                "on_fail": on_fail,
            },
        )

    def subflow(
        self,
        name: str,
        child_flow: LLMFlow,
        state_mapper: Callable | None = None,
    ) -> None:
        """Embed another ``LLMFlow`` as a node inside this flow.

        The child flow runs with isolated state in a nested persistence
        directory under ``subflows/<name>/``. After completion its state
        fields are shallow-merged into the parent state.

        Args:
            name: Node name.
            child_flow: An ``LLMFlow`` instance to embed.
            state_mapper: Optional async or sync callable
                ``(parent_ctx, child_state) -> None`` that seeds child state
                from the parent context before execution.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="subflow",
            metadata={
                "child_flow": child_flow,
                "state_mapper": state_mapper,
            },
        )

    def human_gate(
        self,
        name: str,
        approve_to: str,
        reject_to: str | None = None,
    ) -> None:
        """Register a node that pauses for a human review decision.

        Args:
            name: Node name.
            approve_to: Destination to continue to after approval.
            reject_to: Optional destination to continue to after rejection.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="human_gate",
            metadata={
                "approve_to": approve_to,
                "reject_to": reject_to,
            },
        )

    def spread(
        self,
        name: str,
        branches: dict[str, str],
        join_to: str,
    ) -> None:
        """Register a fan-out node that starts multiple named branches.

        Args:
            name: Node name.
            branches: Mapping of branch names to their first node names.
            join_to: Join node that receives the branch results.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="spread",
            metadata={
                "branches": dict(branches),
                "join_to": join_to,
            },
        )

    def join(
        self,
        name: str,
        branches: list[str],
        reducer: FlowCallable,
        policy: str = "all_required",
        on_fail: str | None = None,
    ) -> None:
        """Register a fan-in node that combines branch outputs.

        Args:
            name: Node name.
            branches: Branch names expected from the upstream spread node.
            reducer: Callable that merges branch results into workflow state.
            policy: Join policy understood by the runtime.
            on_fail: Optional destination when the join policy fails.
        """

        self.nodes[name] = FlowNode(
            name=name,
            type="join",
            metadata={
                "branches": list(branches),
                "reducer": reducer,
                "policy": policy,
                "on_fail": on_fail,
            },
        )

    def add_edge(self, source: str, destination: str, label: str | None = None) -> None:
        """Add a directed edge between two known nodes.

        Args:
            source: Source node name.
            destination: Destination node name.
            label: Optional label stored on the underlying edge.

        Raises:
            KeyError: If either endpoint has not been registered.
        """

        if source not in self.known_node_names or destination not in self.known_node_names:
            missing = source if source not in self.known_node_names else destination
            raise KeyError(f"Unknown flow node: {missing}")
        if source in self._graph_nodes and destination in self._graph_nodes:
            self.builder.add_edge(self._graph_nodes[source], self._graph_nodes[destination], label=label)
        self.edges.append(FlowEdge(source=source, destination=destination, label=label))

    def add_edges(self, edges: list[tuple[str, str]]) -> None:
        """Add multiple directed edges in order."""

        for source, destination in edges:
            self.add_edge(source, destination)

    def chain(self, *node_names: str) -> None:
        """Connect a sequence of nodes with consecutive edges.

        Args:
            *node_names: Ordered node names to connect.

        Raises:
            ValueError: If fewer than two node names are provided.
        """

        if len(node_names) < 2:
            raise ValueError("chain() requires at least two node names")
        for source, destination in zip(node_names, node_names[1:]):
            self.add_edge(source, destination)

    def build(self, validate_graph_structure: bool = True) -> Graph[object, object, object, object]:
        """Build the underlying ``pydantic_graph`` graph.

        Args:
            validate_graph_structure: Whether ``pydantic_graph`` should validate
                the final graph topology before returning it.

        Returns:
            The compiled ``pydantic_graph.Graph`` instance.
        """

        return self.builder.build(validate_graph_structure=validate_graph_structure)

    @property
    def known_node_names(self) -> set[str]:
        """Return all registered node names, including ``start`` and ``end``."""

        return {"start", "end", *self.nodes.keys()}

    def next_nodes(self, source: str) -> list[str]:
        """Return all destinations reachable from a given source node."""

        return [edge.destination for edge in self.edges if edge.source == source]

    def describe(self) -> FlowDescription:
        """Return a JSON-serializable description of the workflow.

        The description is used by the runtime and persistence layer for audit
        output, debugging, and resumability.
        """

        return {
            "name": self.name,
            "state_type": getattr(self.state_type, "__name__", repr(self.state_type)),
            "input_type": getattr(self.input_type, "__name__", None),
            "output_type": getattr(self.output_type, "__name__", None),
            "deps_type": getattr(self.deps_type, "__name__", None),
            "nodes": {
                name: {
                    "type": node.type,
                    "function_name": node.function_name,
                    "metadata": self._serializable_metadata(node.metadata),
                }
                for name, node in self.nodes.items()
            },
            "edges": [
                {
                    "source": edge.source,
                    "destination": edge.destination,
                    "label": edge.label,
                }
                for edge in self.edges
            ],
        }

    def to_dict(self) -> dict[str, object]:
        """Serialize this flow to a ``WorkflowSpec``-compatible dict.

        The output can be written to a YAML file via :meth:`to_yaml` or passed
        back to ``load_workflow_spec`` / ``WorkflowCompiler`` for round-trip
        fidelity.  Type models and callables are serialised by name, so the
        caller must ensure the registries remain available at load time.

        Returns:
            A dict matching the ``WorkflowSpec`` schema.
        """

        nodes: dict[str, object] = {}
        for name, node in self.nodes.items():
            nodes[name] = self._node_to_spec(node)

        return {
            "name": self.name,
            "version": 1,
            "state_model": getattr(self.state_type, "__name__", repr(self.state_type)),
            "input_model": getattr(self.input_type, "__name__", None),
            "output_model": getattr(self.output_type, "__name__", None),
            "deps_model": getattr(self.deps_type, "__name__", None),
            "nodes": nodes,
            "edges": [
                {"from": e.source, "to": e.destination}
                for e in self.edges
            ],
        }

    def _node_to_spec(self, node: FlowNode) -> dict[str, object]:
        """Convert a single ``FlowNode`` into a ``NodeSpec``-compatible dict."""

        meta = node.metadata

        if node.type == "step":
            d: dict[str, object] = {"type": "step", "function": node.function_name or ""}
            retries = meta.get("retries", 0)
            timeout = meta.get("timeout")
            if retries:
                d["retries"] = retries
            if timeout is not None:
                d["timeout"] = timeout
            return d

        if node.type == "route":
            d = {"type": "route", "selector": meta["selector"], "routes": meta["routes"]}
            if meta.get("fallback"):
                d["fallback"] = meta["fallback"]
            return d

        if node.type == "draft_critique_revise":
            d = {"type": "draft_critique_revise"}
            d["draft"] = _callable_name(meta["draft"])
            d["critique"] = _callable_name(meta["critique"])
            d["revise"] = _callable_name(meta["revise"])
            if meta.get("max_iters", 2) != 2:
                d["max_iters"] = meta["max_iters"]
            if meta.get("on_fail"):
                d["on_fail"] = meta["on_fail"]
            return d

        if node.type == "extract_validate_repair":
            d = {"type": "extract_validate_repair"}
            d["extract"] = _callable_name(meta["extract"])
            d["validate"] = _callable_name(meta["validate"])
            d["repair"] = _callable_name(meta["repair"])
            if meta.get("max_iters", 2) != 2:
                d["max_iters"] = meta["max_iters"]
            if meta.get("on_fail"):
                d["on_fail"] = meta["on_fail"]
            return d

        if node.type == "sequential_loop":
            d = {"type": "sequential_loop"}
            d["steps"] = [
                {"name": step["name"], "function": _callable_name(step["fn"])}
                for step in meta["steps"]
            ]
            d["check"] = meta["check"]
            if meta.get("max_iters", 2) != 2:
                d["max_iters"] = meta["max_iters"]
            if meta.get("on_fail"):
                d["on_fail"] = meta["on_fail"]
            return d

        if node.type == "orchestrator_worker":
            d = {"type": "orchestrator_worker"}
            d["orchestrator"] = _callable_name(meta["orchestrator"])
            d["worker"] = _callable_name(meta["worker"])
            if meta.get("synthesizer"):
                d["synthesizer"] = _callable_name(meta["synthesizer"])
            if meta.get("max_workers", 5) != 5:
                d["max_workers"] = meta["max_workers"]
            if meta.get("on_fail"):
                d["on_fail"] = meta["on_fail"]
            return d

        if node.type == "human_gate":
            d = {"type": "human_gate", "approve_to": meta["approve_to"]}
            if meta.get("reject_to"):
                d["reject_to"] = meta["reject_to"]
            return d

        if node.type == "spread":
            return {"type": "spread", "branches": meta["branches"], "join_to": meta["join_to"]}

        if node.type == "join":
            d = {"type": "join"}
            d["branches"] = meta["branches"]
            d["reducer"] = _callable_name(meta["reducer"])
            if meta.get("policy", "all_required") != "all_required":
                d["policy"] = meta["policy"]
            if meta.get("on_fail"):
                d["on_fail"] = meta["on_fail"]
            return d

        if node.type == "subflow":
            d = {"type": "subflow"}
            child = meta.get("child_flow")
            if isinstance(child, LLMFlow):
                d["child_flow_spec"] = child.to_dict()
            if meta.get("state_mapper"):
                d["state_mapper"] = _callable_name(meta["state_mapper"])
            return d

        raise ValueError(f"Unknown node type: {node.type}")

    def to_yaml(self, path: str | Path) -> None:
        """Write this flow's ``WorkflowSpec`` to a YAML file.

        Args:
            path: Destination file path.

        Example:
            .. code-block:: python

                flow.to_yaml("exported_workflow.yaml")
        """

        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def _serializable_metadata(self, metadata: dict[str, object]) -> SerializableMetadata:
        """Convert callable-heavy node metadata into JSON-safe primitives."""

        serializable: SerializableMetadata = {}
        for key, value in metadata.items():
            if callable(value):
                serializable[key] = getattr(value, "__name__", repr(value))
            elif isinstance(value, dict):
                serializable[key] = {
                    inner_key: getattr(inner_value, "__name__", inner_value)
                    if callable(inner_value)
                    else inner_value
                    for inner_key, inner_value in value.items()
                }
            elif isinstance(value, LLMFlow):
                serializable[key] = value.name
            else:
                serializable[key] = value
        return serializable
