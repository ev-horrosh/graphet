"""Validation helpers for declarative workflow specs."""

from __future__ import annotations


from collections import defaultdict, deque

from graphet.registry.functions import FunctionRegistry
from graphet.registry.states import StateRegistry
from graphet.specs.nodes import (
    DraftCritiqueReviseSpec,
    ExtractValidateRepairSpec,
    HumanGateSpec,
    JoinNodeSpec,
    RouteNodeSpec,
    SpreadNodeSpec,
    StepNodeSpec,
)
from graphet.specs.workflow import WorkflowSpec


class WorkflowValidationError(ValueError):
    """Raised when a workflow spec violates compile-time constraints."""


def validate_workflow_spec(
    spec: WorkflowSpec,
    function_registry: FunctionRegistry,
    state_registry: StateRegistry,
) -> None:
    """Validate a workflow spec before compilation.

    This checks registry references, control-flow integrity, branch/join
    constraints, reachability, and end-to-end termination.
    """

    _require_model(state_registry, spec.state_model, "state_model")
    _require_optional_model(state_registry, spec.input_model, "input_model")
    _require_optional_model(state_registry, spec.output_model, "output_model")
    _require_optional_model(state_registry, spec.deps_model, "deps_model")

    known_nodes = {"start", "end", *spec.nodes.keys()}
    outgoing_edges = _collect_outgoing_edges(spec)
    branch_join_targets = _collect_branch_join_targets(spec, outgoing_edges)

    spread_branches_by_join: dict[str, set[str]] = {}
    join_specs: dict[str, JoinNodeSpec] = {}

    for node_name, node_spec in spec.nodes.items():
        if isinstance(node_spec, StepNodeSpec):
            _require_function(function_registry, node_spec.function)
        elif isinstance(node_spec, RouteNodeSpec):
            for target in node_spec.routes.values():
                _require_target(node_name, target, known_nodes)
            if node_spec.fallback:
                _require_target(node_name, node_spec.fallback, known_nodes)
        elif isinstance(node_spec, (DraftCritiqueReviseSpec, ExtractValidateRepairSpec)):
            if isinstance(node_spec, DraftCritiqueReviseSpec):
                _require_function(function_registry, node_spec.draft)
                _require_function(function_registry, node_spec.critique)
                _require_function(function_registry, node_spec.revise)
            else:
                _require_function(function_registry, node_spec.extract)
                _require_function(function_registry, node_spec.validate_fn)
                _require_function(function_registry, node_spec.repair)
            if node_spec.on_fail:
                _require_target(node_name, node_spec.on_fail, known_nodes)
        elif isinstance(node_spec, HumanGateSpec):
            _require_target(node_name, node_spec.approve_to, known_nodes)
            if node_spec.reject_to:
                _require_target(node_name, node_spec.reject_to, known_nodes)
        elif isinstance(node_spec, SpreadNodeSpec):
            for target in node_spec.branches.values():
                _require_target(node_name, target, known_nodes)
            _require_target(node_name, node_spec.join_to, known_nodes)
            spread_branches_by_join[node_spec.join_to] = set(node_spec.branches)
        elif isinstance(node_spec, JoinNodeSpec):
            _require_function(function_registry, node_spec.reducer)
            if node_spec.on_fail:
                _require_target(node_name, node_spec.on_fail, known_nodes)
            join_specs[node_name] = node_spec

    for node_name, node_spec in join_specs.items():
        declared_branches = spread_branches_by_join.get(node_name)
        if declared_branches is None:
            raise WorkflowValidationError(f"Join node '{node_name}' is not targeted by any spread node")
        missing_branches = sorted(set(node_spec.branches) - declared_branches)
        if missing_branches:
            raise WorkflowValidationError(
                f"Join node '{node_name}' references undeclared branches: {', '.join(missing_branches)}"
            )

    _validate_linear_runtime_edges(spec, outgoing_edges, branch_join_targets)
    _validate_branch_runtime_nodes(spec, branch_join_targets)

    adjacency = _build_runtime_adjacency(spec, known_nodes, branch_join_targets)

    reachable = _reachable_nodes(adjacency)
    unreachable = sorted(set(spec.nodes) - reachable)
    if unreachable:
        raise WorkflowValidationError(f"Unreachable nodes: {', '.join(unreachable)}")

    can_reach_end = _nodes_that_can_reach_end(adjacency)
    dead_end_nodes = sorted(node for node in spec.nodes if node in reachable and node not in can_reach_end)
    if dead_end_nodes:
        raise WorkflowValidationError(f"Reachable nodes cannot reach end: {', '.join(dead_end_nodes)}")


def _reachable_nodes(adjacency: dict[str, set[str]]) -> set[str]:
    """Return all nodes reachable from ``start``."""

    seen = set()
    queue = deque(["start"])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency.get(node, set()):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def _nodes_that_can_reach_end(adjacency: dict[str, set[str]]) -> set[str]:
    """Return all nodes that can eventually reach ``end``."""

    reverse_adjacency: dict[str, set[str]] = defaultdict(set)
    for source, targets in adjacency.items():
        for target in targets:
            reverse_adjacency[target].add(source)

    seen = {"end"}
    queue = deque(["end"])
    while queue:
        node = queue.popleft()
        for predecessor in reverse_adjacency.get(node, set()):
            if predecessor not in seen:
                seen.add(predecessor)
                queue.append(predecessor)
    return seen


def _collect_outgoing_edges(spec: WorkflowSpec) -> dict[str, list[str]]:
    """Group explicit outgoing edges by source node."""

    outgoing_edges: dict[str, list[str]] = defaultdict(list)
    for edge in spec.edges:
        outgoing_edges[edge.from_].append(edge.to)
    return outgoing_edges


def _collect_branch_join_targets(spec: WorkflowSpec, outgoing_edges: dict[str, list[str]]) -> dict[str, str]:
    """Map branch-local nodes to the join node that terminates their branch."""

    branch_join_targets: dict[str, str] = {}
    for node_spec in spec.nodes.values():
        if not isinstance(node_spec, SpreadNodeSpec):
            continue
        join_to = node_spec.join_to
        for branch_start in node_spec.branches.values():
            queue = deque([branch_start])
            while queue:
                node_name = queue.popleft()
                if node_name in {join_to, "end"} or node_name in branch_join_targets:
                    continue
                branch_join_targets[node_name] = join_to
                queue.extend(outgoing_edges.get(node_name, []))
    return branch_join_targets


def _build_runtime_adjacency(
    spec: WorkflowSpec,
    known_nodes: set[str],
    branch_join_targets: dict[str, str],
) -> dict[str, set[str]]:
    """Build the runtime control-flow graph used for validation checks."""

    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in spec.edges:
        _require_target(edge.from_, edge.from_, known_nodes)
        _require_target(edge.from_, edge.to, known_nodes)
        adjacency[edge.from_].add(edge.to)

    for node_name, node_spec in spec.nodes.items():
        if isinstance(node_spec, RouteNodeSpec):
            adjacency[node_name].update(node_spec.routes.values())
            if node_spec.fallback:
                adjacency[node_name].add(node_spec.fallback)
        elif isinstance(node_spec, HumanGateSpec):
            adjacency[node_name].add(node_spec.approve_to)
            if node_spec.reject_to:
                adjacency[node_name].add(node_spec.reject_to)
        elif isinstance(node_spec, (DraftCritiqueReviseSpec, ExtractValidateRepairSpec)):
            if node_spec.on_fail:
                adjacency[node_name].add(node_spec.on_fail)
        elif isinstance(node_spec, SpreadNodeSpec):
            adjacency[node_name].update(node_spec.branches.values())
            adjacency[node_name].add(node_spec.join_to)
        elif isinstance(node_spec, JoinNodeSpec):
            if node_spec.on_fail:
                adjacency[node_name].add(node_spec.on_fail)

    for node_name, join_to in branch_join_targets.items():
        node_spec = spec.nodes.get(node_name)
        if isinstance(node_spec, StepNodeSpec) and not adjacency.get(node_name):
            adjacency[node_name].add(join_to)

    return adjacency


def _validate_linear_runtime_edges(
    spec: WorkflowSpec,
    outgoing_edges: dict[str, list[str]],
    branch_join_targets: dict[str, str],
) -> None:
    """Ensure linear nodes have exactly one explicit outgoing edge when required."""

    for node_name, node_spec in spec.nodes.items():
        if not isinstance(node_spec, StepNodeSpec | DraftCritiqueReviseSpec | ExtractValidateRepairSpec | JoinNodeSpec):
            continue
        next_nodes = outgoing_edges.get(node_name, [])
        if not next_nodes:
            if node_name in branch_join_targets:
                continue
            raise WorkflowValidationError(f"No outgoing edge from '{node_name}'")
        if len(next_nodes) > 1:
            raise WorkflowValidationError(
                f"Node '{node_name}' has multiple outgoing edges; use a route node instead"
            )


def _validate_branch_runtime_nodes(spec: WorkflowSpec, branch_join_targets: dict[str, str]) -> None:
    """Reject node types that the current spread-branch runtime cannot execute."""

    allowed_branch_node_types = {"step", "route", "draft_critique_revise", "extract_validate_repair"}
    unsupported_branch_nodes = sorted(
        node_name
        for node_name, join_to in branch_join_targets.items()
        if (node_spec := spec.nodes.get(node_name)) is not None
        and node_name != join_to
        and node_spec.type not in allowed_branch_node_types
    )
    if unsupported_branch_nodes:
        details = ", ".join(f"{node_name} ({spec.nodes[node_name].type})" for node_name in unsupported_branch_nodes)
        raise WorkflowValidationError(f"Unsupported node types inside spread branches: {details}")


def _require_function(function_registry: FunctionRegistry, name: str) -> None:
    """Require a named function to exist in the registry."""

    if name not in function_registry:
        raise WorkflowValidationError(f"Unknown function reference: {name}")


def _require_model(state_registry: StateRegistry, name: str, label: str) -> None:
    """Require a named model to exist in the state registry."""

    if name not in state_registry:
        raise WorkflowValidationError(f"Unknown {label}: {name}")


def _require_optional_model(state_registry: StateRegistry, name: str | None, label: str) -> None:
    """Require an optional model only when a name is provided."""

    if name is not None:
        _require_model(state_registry, name, label)


def _require_target(source: str, target: str, known_nodes: set[str]) -> None:
    """Require an edge or runtime target to reference a known node name."""

    if target not in known_nodes:
        raise WorkflowValidationError(f"Unknown target '{target}' referenced from '{source}'")
