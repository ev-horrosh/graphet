import pytest
from dataclasses import dataclass

from graphet import FunctionRegistry, StateRegistry, WorkflowCompiler
from graphet.compiler.validators import WorkflowValidationError
from graphet.specs import load_workflow_spec_from_text


@dataclass
class DemoInput:
    text: str


@dataclass
class DemoState:
    text: str | None = None


@dataclass
class DemoResult:
    text: str


async def extract(ctx):
    ctx.state.text = ctx.inputs.text


async def finish(ctx):
    return DemoResult(text=ctx.state.text or "")


def _regs():
    fr = FunctionRegistry()
    fr.register("extract", extract)
    fr.register("finish", finish)
    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)
    return fr, sr


def test_compiler_builds_step_only_flow():
    fr, sr = _regs()
    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  extract:
    type: step
    function: extract
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: extract
  - from: extract
    to: finish
  - from: finish
    to: end
"""
    )

    flow = WorkflowCompiler(fr, sr).compile(spec)
    assert flow.name == "demo"
    assert sorted(flow.nodes) == ["extract", "finish"]


def test_compiler_builds_route_and_loop_nodes():
    async def classify(ctx):
        ctx.state.text = "lead"

    async def draft(ctx):
        ctx.state.text = "draft"

    async def critique(ctx):
        return True

    async def revise(ctx):
        ctx.state.text = "revised"

    async def send(ctx):
        return DemoResult(text=ctx.state.text or "")

    fr = FunctionRegistry()
    fr.register("classify", classify)
    fr.register("draft", draft)
    fr.register("critique", critique)
    fr.register("revise", revise)
    fr.register("send", send)

    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)

    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  classify:
    type: step
    function: classify
  route_by_kind:
    type: route
    selector: state.text
    routes:
      lead: review_loop
    fallback: send
  review_loop:
    type: draft_critique_revise
    draft: draft
    critique: critique
    revise: revise
    max_iters: 2
    on_fail: send
  send:
    type: step
    function: send
edges:
  - from: start
    to: classify
  - from: classify
    to: route_by_kind
  - from: review_loop
    to: send
  - from: send
    to: end
"""
    )

    flow = WorkflowCompiler(fr, sr).compile(spec)
    assert flow.nodes["route_by_kind"].type == "route"
    assert flow.nodes["review_loop"].type == "draft_critique_revise"


def test_compiler_builds_spread_and_join_nodes():
    async def prepare(ctx):
        ctx.state.text = ctx.inputs.text

    async def draft_fast(ctx):
        ctx.state.text = "fast"

    async def draft_deep(ctx):
        ctx.state.text = "deep"

    def reduce_results(ctx, branch_results):
        ctx.state.text = str(len(branch_results))

    async def finish(ctx):
        return DemoResult(text=ctx.state.text or "")

    fr = FunctionRegistry()
    fr.register("prepare", prepare)
    fr.register("draft_fast", draft_fast)
    fr.register("draft_deep", draft_deep)
    fr.register("reduce_results", reduce_results)
    fr.register("finish", finish)

    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)

    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  prepare:
    type: step
    function: prepare
  fan_out:
    type: spread
    branches:
      fast: draft_fast
      deep: draft_deep
    join_to: join_drafts
  draft_fast:
    type: step
    function: draft_fast
  draft_deep:
    type: step
    function: draft_deep
  join_drafts:
    type: join
    branches: [fast, deep]
    reducer: reduce_results
    policy: all_required
    on_fail: finish
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: prepare
  - from: prepare
    to: fan_out
  - from: join_drafts
    to: finish
  - from: finish
    to: end
"""
    )

    flow = WorkflowCompiler(fr, sr).compile(spec)
    assert flow.nodes["fan_out"].type == "spread"
    assert flow.nodes["join_drafts"].type == "join"
    assert flow.nodes["join_drafts"].metadata["reducer"].__name__ == "reduce_results"


def test_compiler_builds_extract_validate_repair_node():
    async def extract_invoice(ctx):
        ctx.state.text = "raw"

    async def validate_invoice(ctx):
        return True

    async def repair_invoice(ctx):
        ctx.state.text = "fixed"

    async def finish(ctx):
        return DemoResult(text=ctx.state.text or "")

    fr = FunctionRegistry()
    fr.register("extract_invoice", extract_invoice)
    fr.register("validate_invoice", validate_invoice)
    fr.register("repair_invoice", repair_invoice)
    fr.register("finish", finish)

    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)

    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  repair_loop:
    type: extract_validate_repair
    extract: extract_invoice
    validate: validate_invoice
    repair: repair_invoice
    max_iters: 2
    on_fail: finish
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: repair_loop
  - from: repair_loop
    to: finish
  - from: finish
    to: end
"""
    )

    flow = WorkflowCompiler(fr, sr).compile(spec)
    assert flow.nodes["repair_loop"].type == "extract_validate_repair"
    assert flow.nodes["repair_loop"].metadata["extract"].__name__ == "extract_invoice"
    assert flow.nodes["repair_loop"].metadata["validate"].__name__ == "validate_invoice"
    assert flow.nodes["repair_loop"].metadata["repair"].__name__ == "repair_invoice"


def test_compiler_builds_human_gate_node():
    async def draft(ctx):
        ctx.state.text = ctx.inputs.text

    async def finish(ctx):
        return DemoResult(text=ctx.state.text or "")

    fr = FunctionRegistry()
    fr.register("draft", draft)
    fr.register("finish", finish)

    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)

    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  draft:
    type: step
    function: draft
  human_review:
    type: human_gate
    approve_to: finish
    reject_to: draft
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: draft
  - from: draft
    to: human_review
  - from: finish
    to: end
"""
    )

    flow = WorkflowCompiler(fr, sr).compile(spec)
    assert flow.nodes["human_review"].type == "human_gate"
    assert flow.nodes["human_review"].metadata["approve_to"] == "finish"
    assert flow.nodes["human_review"].metadata["reject_to"] == "draft"


def test_compiler_rejects_join_policies_that_are_not_implemented():
    fr, sr = _regs()

    with pytest.raises(Exception, match="best_effort"):
        load_workflow_spec_from_text(
            """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  extract:
    type: step
    function: extract
  fan_out:
    type: spread
    branches:
      fast: finish
    join_to: join_drafts
  join_drafts:
    type: join
    branches: [fast]
    reducer: finish
    policy: best_effort
edges:
  - from: start
    to: extract
  - from: extract
    to: fan_out
  - from: join_drafts
    to: end
"""
        )


def test_compiler_rejects_linear_nodes_with_multiple_outgoing_edges():
    fr, sr = _regs()
    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  extract:
    type: step
    function: extract
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: extract
  - from: extract
    to: finish
  - from: extract
    to: end
  - from: finish
    to: end
"""
    )

    with pytest.raises(WorkflowValidationError, match="multiple outgoing"):
        WorkflowCompiler(fr, sr).compile(spec)


def test_compiler_rejects_linear_nodes_without_outgoing_edges():
    fr, sr = _regs()
    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  extract:
    type: step
    function: extract
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: extract
  - from: extract
    to: finish
"""
    )

    with pytest.raises(WorkflowValidationError, match="No outgoing edge"):
        WorkflowCompiler(fr, sr).compile(spec)


def test_compiler_rejects_reachable_nodes_that_cannot_reach_end():
    fr, sr = _regs()
    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  extract:
    type: step
    function: extract
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: extract
  - from: extract
    to: finish
  - from: finish
    to: extract
"""
    )

    with pytest.raises(WorkflowValidationError, match="cannot reach end"):
        WorkflowCompiler(fr, sr).compile(spec)


def test_compiler_rejects_human_gate_nodes_inside_spread_branches():
    async def prepare(ctx):
        ctx.state.text = ctx.inputs.text

    def reduce_results(ctx, branch_results):
        ctx.state.text = str(len(branch_results))

    async def finish(ctx):
        return DemoResult(text=ctx.state.text or "")

    fr = FunctionRegistry()
    fr.register("prepare", prepare)
    fr.register("reduce_results", reduce_results)
    fr.register("finish", finish)

    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)

    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  prepare:
    type: step
    function: prepare
  fan_out:
    type: spread
    branches:
      fast: approval_gate
    join_to: join_drafts
  approval_gate:
    type: human_gate
    approve_to: join_drafts
  join_drafts:
    type: join
    branches: [fast]
    reducer: reduce_results
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: prepare
  - from: prepare
    to: fan_out
  - from: join_drafts
    to: finish
  - from: finish
    to: end
"""
    )

    with pytest.raises(WorkflowValidationError, match="spread branches"):
        WorkflowCompiler(fr, sr).compile(spec)


def test_compiler_rejects_join_branch_names_not_declared_by_spread():
    async def prepare(ctx):
        ctx.state.text = ctx.inputs.text

    async def draft_fast(ctx):
        ctx.state.text = "fast"

    def reduce_results(ctx, branch_results):
        ctx.state.text = str(len(branch_results))

    async def finish(ctx):
        return DemoResult(text=ctx.state.text or "")

    fr = FunctionRegistry()
    fr.register("prepare", prepare)
    fr.register("draft_fast", draft_fast)
    fr.register("reduce_results", reduce_results)
    fr.register("finish", finish)

    sr = StateRegistry()
    sr.register("DemoInput", DemoInput)
    sr.register("DemoState", DemoState)
    sr.register("DemoResult", DemoResult)

    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
input_model: DemoInput
output_model: DemoResult
nodes:
  prepare:
    type: step
    function: prepare
  fan_out:
    type: spread
    branches:
      fast: draft_fast
    join_to: join_drafts
  draft_fast:
    type: step
    function: draft_fast
  join_drafts:
    type: join
    branches: [fast, deep]
    reducer: reduce_results
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: prepare
  - from: prepare
    to: fan_out
  - from: join_drafts
    to: finish
  - from: finish
    to: end
"""
    )

    with pytest.raises(WorkflowValidationError, match="deep"):
        WorkflowCompiler(fr, sr).compile(spec)
