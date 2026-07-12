"""Compile declarative workflow specs into executable ``LLMFlow`` objects."""

from __future__ import annotations


from graphet.compiler.validators import validate_workflow_spec
from graphet.flow import LLMFlow
from graphet.registry.functions import FunctionRegistry
from graphet.registry.states import StateRegistry
from graphet.register import get_default_function_registry, get_default_state_registry
from graphet.specs.nodes import (
    DraftCritiqueReviseSpec,
    ExtractValidateRepairSpec,
    HumanGateSpec,
    JoinNodeSpec,
    OrchestratorWorkerSpec,
    RouteNodeSpec,
    SequentialLoopSpec,
    SpreadNodeSpec,
    StepNodeSpec,
    SubflowSpec,
)
from graphet.specs.workflow import WorkflowSpec


class WorkflowCompiler:
    """Convert validated workflow specs into executable ``LLMFlow`` objects.

    The compiler resolves named functions and state models from registries,
    creates the appropriate runtime nodes on an :class:`LLMFlow`, and wires the
    declared edges into the final graph structure.

    If no registries are provided the compiler falls back to the default
    registries populated by the ``@register`` / ``@register_model`` decorators
    from :mod:`graphet.register`.
    """

    def __init__(
        self,
        function_registry: FunctionRegistry | None = None,
        state_registry: StateRegistry | None = None,
        extra_flows: dict[str, LLMFlow] | None = None,
    ) -> None:
        """Initialize the compiler with lookup registries.

        Args:
            function_registry: Registry used to resolve step/reducer callables.
                Falls back to the default ``@register`` registry when ``None``.
            state_registry: Registry used to resolve state, input, output, and
                dependency model types.  Falls back to the default
                ``@register_model`` registry when ``None``.
            extra_flows: Compiled child flows available for subflow nodes.
        """

        self.function_registry = function_registry or get_default_function_registry()
        self.state_registry = state_registry or get_default_state_registry()
        self.extra_flows = extra_flows or {}

    def compile(self, spec: WorkflowSpec) -> LLMFlow:
        """Compile a workflow spec into an executable :class:`LLMFlow`.

        Args:
            spec: Declarative workflow definition to compile.

        Returns:
            A fully populated flow with nodes and edges registered.

        Raises:
            WorkflowValidationError: If the spec fails pre-compilation checks.
            KeyError: If the spec references unknown registry entries.
            NotImplementedError: If the spec uses a node type the compiler does
                not yet support.
        """

        validate_workflow_spec(spec, self.function_registry, self.state_registry)
        flow = LLMFlow(
            name=spec.name,
            state_type=self.state_registry.get(spec.state_model),
            input_type=self.state_registry.get_optional(spec.input_model),
            output_type=self.state_registry.get_optional(spec.output_model),
            deps_type=self.state_registry.get_optional(spec.deps_model),
        )

        for node_name, node_spec in spec.nodes.items():
            if isinstance(node_spec, StepNodeSpec):
                kwargs: dict[str, object] = {"name": node_name}
                if node_spec.retries:
                    kwargs["retries"] = node_spec.retries
                if node_spec.timeout is not None:
                    kwargs["timeout"] = node_spec.timeout
                flow.step(**kwargs)(self.function_registry.get(node_spec.function))
            elif isinstance(node_spec, RouteNodeSpec):
                flow.route(
                    name=node_name,
                    selector=node_spec.selector,
                    routes=node_spec.routes,
                    fallback=node_spec.fallback,
                )
            elif isinstance(node_spec, DraftCritiqueReviseSpec):
                flow.loop(
                    name=node_name,
                    type=node_spec.type,
                    draft=self.function_registry.get(node_spec.draft),
                    critique=self.function_registry.get(node_spec.critique),
                    revise=self.function_registry.get(node_spec.revise),
                    max_iters=node_spec.max_iters,
                    on_fail=node_spec.on_fail,
                )
            elif isinstance(node_spec, ExtractValidateRepairSpec):
                flow.extract_validate_repair(
                    name=node_name,
                    extract=self.function_registry.get(node_spec.extract),
                    validate=self.function_registry.get(node_spec.validate_fn),
                    repair=self.function_registry.get(node_spec.repair),
                    max_iters=node_spec.max_iters,
                    on_fail=node_spec.on_fail,
                )
            elif isinstance(node_spec, OrchestratorWorkerSpec):
                flow.orchestrator_worker(
                    name=node_name,
                    orchestrator=self.function_registry.get(node_spec.orchestrator),
                    worker=self.function_registry.get(node_spec.worker),
                    synthesizer=self.function_registry.get(node_spec.synthesizer) if node_spec.synthesizer else None,
                    max_workers=node_spec.max_workers,
                    on_fail=node_spec.on_fail,
                )
            elif isinstance(node_spec, SequentialLoopSpec):
                flow.sequential_loop(
                    name=node_name,
                    steps=[
                        {"name": s.name, "fn": self.function_registry.get(s.function)}
                        for s in node_spec.steps
                    ],
                    check=node_spec.check,
                    max_iters=node_spec.max_iters,
                    on_fail=node_spec.on_fail,
                )
            elif isinstance(node_spec, HumanGateSpec):
                flow.human_gate(
                    name=node_name,
                    approve_to=node_spec.approve_to,
                    reject_to=node_spec.reject_to,
                )
            elif isinstance(node_spec, SpreadNodeSpec):
                flow.spread(
                    name=node_name,
                    branches=node_spec.branches,
                    join_to=node_spec.join_to,
                )
            elif isinstance(node_spec, JoinNodeSpec):
                flow.join(
                    name=node_name,
                    branches=node_spec.branches,
                    reducer=self.function_registry.get(node_spec.reducer),
                    policy=node_spec.policy,
                    on_fail=node_spec.on_fail,
                )
            elif isinstance(node_spec, SubflowSpec):
                if node_spec.child_flow_spec:
                    child_flow = self._compile_inline_flow(node_spec.child_flow_spec)
                else:
                    child_flow = self.extra_flows.get(node_spec.child_flow)
                    if child_flow is None:
                        raise KeyError(
                            f"Unknown child flow {node_spec.child_flow!r} for subflow node {node_name!r}. "
                            f"Available: {sorted(self.extra_flows)}"
                        )
                state_mapper = (
                    self.function_registry.get(node_spec.state_mapper)
                    if node_spec.state_mapper
                    else None
                )
                flow.subflow(name=node_name, child_flow=child_flow, state_mapper=state_mapper)
            else:
                raise NotImplementedError(
                    f"Compiler does not yet support node type {node_spec.type!r} for {node_name!r}"
                )

        for edge in spec.edges:
            flow.add_edge(edge.from_, edge.to)

        return flow

    def _compile_inline_flow(self, spec_dict: dict) -> LLMFlow:
        """Compile an inline child flow spec embedded in a subflow node."""
        child_spec = WorkflowSpec.model_validate(spec_dict)
        return self.compile(child_spec)
