"""Tests for LLMFlow.to_dict() and LLMFlow.to_yaml()."""

import asyncio
from dataclasses import dataclass, field

import yaml
import pytest

from graphet import (
    Subtask,
    WorkflowCompiler,
    WorkflowEngine,
    load_workflow_spec,
    load_workflow_spec_from_text,
)
from graphet.flow import LLMFlow
from graphet.node import FlowNode
from graphet.persistence import FilePersistence
from graphet.registry.functions import FunctionRegistry
from graphet.registry.states import StateRegistry


@dataclass
class _S:
    val: str = ""


@dataclass
class _I:
    val: str


@dataclass
class _O:
    result: str | None = None


def _make_step_flow():
    flow = LLMFlow("test_step_flow", state_type=_S, input_type=_I, output_type=_O)
    fr = FunctionRegistry()
    sr = StateRegistry()
    sr.register("_S", _S)
    sr.register("_I", _I)
    sr.register("_O", _O)

    @flow.step()
    async def prepare(ctx):
        ctx.state.val = ctx.inputs.val

    @flow.step()
    async def uppercase(ctx):
        ctx.state.val = ctx.state.val.upper()

    @flow.step()
    async def finish(ctx):
        return _O(result=ctx.state.val)

    fr.register("prepare", prepare)
    fr.register("uppercase", uppercase)
    fr.register("finish", finish)
    flow.add_edge("start", "prepare")
    flow.add_edge("prepare", "uppercase")
    flow.add_edge("uppercase", "finish")
    flow.add_edge("finish", "end")

    return flow, fr, sr


def test_step_flow_to_dict_shape():
    flow, _, _ = _make_step_flow()
    d = flow.to_dict()

    assert d["name"] == "test_step_flow"
    assert d["version"] == 1
    assert d["state_model"] == "_S"
    assert d["input_model"] == "_I"
    assert d["output_model"] == "_O"
    assert d["deps_model"] is None

    nodes = d["nodes"]
    assert nodes["prepare"]["type"] == "step"
    assert nodes["prepare"]["function"] == "prepare"
    assert nodes["uppercase"]["type"] == "step"
    assert nodes["uppercase"]["function"] == "uppercase"
    assert nodes["finish"]["type"] == "step"
    assert nodes["finish"]["function"] == "finish"

    edges = d["edges"]
    assert {"from": "start", "to": "prepare"} in edges
    assert {"from": "finish", "to": "end"} in edges


def test_step_flow_to_dict_omits_default_retries_and_timeout():
    flow, _, _ = _make_step_flow()
    d = flow.to_dict()
    for node_name in ("prepare", "uppercase", "finish"):
        assert "retries" not in d["nodes"][node_name]
        assert "timeout" not in d["nodes"][node_name]


def test_route_to_dict_shape():
    flow = LLMFlow("test_route", state_type=_S, output_type=_O)
    flow.route("classify", selector="state.priority", routes={"urgent": "escalate", "normal": "done"}, fallback="done")

    d = flow.to_dict()
    n = d["nodes"]["classify"]
    assert n["type"] == "route"
    assert n["selector"] == "state.priority"
    assert n["routes"] == {"urgent": "escalate", "normal": "done"}
    assert n["fallback"] == "done"


def test_route_to_dict_omits_fallback_when_none():
    flow = LLMFlow("test_route", state_type=_S)
    flow.route("classify", selector="state.x", routes={"a": "b"})
    assert "fallback" not in flow.to_dict()["nodes"]["classify"]


def test_draft_critique_revise_to_dict_shape():
    flow = LLMFlow("test_loop", state_type=_S)

    async def d(ctx): return "draft"
    async def c(ctx): return True
    async def r(ctx): None

    flow.loop("review", type="draft_critique_revise", draft=d, critique=c, revise=r, max_iters=3, on_fail="fallback")

    n = flow.to_dict()["nodes"]["review"]
    assert n["type"] == "draft_critique_revise"
    assert n["draft"] == "d"
    assert n["critique"] == "c"
    assert n["revise"] == "r"
    assert n["max_iters"] == 3
    assert n["on_fail"] == "fallback"


def test_extract_validate_repair_to_dict_shape():
    flow = LLMFlow("test_evr", state_type=_S)

    async def e(ctx): return "data"
    async def v(ctx): return True
    async def r(ctx): None

    flow.extract_validate_repair("evr", extract=e, validate=v, repair=r)

    n = flow.to_dict()["nodes"]["evr"]
    assert n["type"] == "extract_validate_repair"
    assert n["extract"] == "e"
    assert n["validate"] == "v"
    assert n["repair"] == "r"


def test_sequential_loop_to_dict_shape():
    flow = LLMFlow("test_seq", state_type=_S)

    async def a(ctx): None
    async def check(ctx): return True
    async def b(ctx): None

    flow.sequential_loop("pipeline", steps=[{"name": "a", "fn": a}, {"name": "check", "fn": check}, {"name": "b", "fn": b}], check=1, max_iters=5)

    n = flow.to_dict()["nodes"]["pipeline"]
    assert n["type"] == "sequential_loop"
    assert n["steps"] == [{"name": "a", "function": "a"}, {"name": "check", "function": "check"}, {"name": "b", "function": "b"}]
    assert n["check"] == 1
    assert n["max_iters"] == 5


def test_orchestrator_worker_to_dict_shape():
    flow = LLMFlow("test_ow", state_type=_S)

    async def plan(ctx): return [Subtask(id="1", description="x")]
    async def work(ctx, s): return "done"
    async def syn(ctx, results): None

    flow.orchestrator_worker("research", orchestrator=plan, worker=work, synthesizer=syn, max_workers=3, on_fail="cleanup")

    n = flow.to_dict()["nodes"]["research"]
    assert n["type"] == "orchestrator_worker"
    assert n["orchestrator"] == "plan"
    assert n["worker"] == "work"
    assert n["synthesizer"] == "syn"
    assert n["max_workers"] == 3
    assert n["on_fail"] == "cleanup"


def test_human_gate_to_dict_shape():
    flow = LLMFlow("test_hg", state_type=_S)
    flow.human_gate("review", approve_to="done", reject_to="fix")
    n = flow.to_dict()["nodes"]["review"]
    assert n["type"] == "human_gate"
    assert n["approve_to"] == "done"
    assert n["reject_to"] == "fix"


def test_human_gate_omits_reject_to_when_none():
    flow = LLMFlow("test_hg", state_type=_S)
    flow.human_gate("review", approve_to="done")
    assert "reject_to" not in flow.to_dict()["nodes"]["review"]


def test_spread_join_to_dict_shape():
    flow = LLMFlow("test_spread", state_type=_S)

    async def r(ctx, branch_results): None

    flow.spread("fan_out", branches={"a": "step_a", "b": "step_b"}, join_to="fan_in")
    flow.join("fan_in", branches=["a", "b"], reducer=r)

    nodes = flow.to_dict()["nodes"]
    assert nodes["fan_out"]["type"] == "spread"
    assert nodes["fan_out"]["branches"] == {"a": "step_a", "b": "step_b"}
    assert nodes["fan_out"]["join_to"] == "fan_in"
    assert nodes["fan_in"]["type"] == "join"
    assert nodes["fan_in"]["branches"] == ["a", "b"]
    assert nodes["fan_in"]["reducer"] == "r"


def test_subflow_to_dict_inlines_child_spec():
    child = LLMFlow("child", state_type=_S, output_type=_O)

    async def up(ctx):
        ctx.state.val = ctx.state.val.upper()

    @child.step()
    async def finish(ctx):
        return _O(result=ctx.state.val)

    child.add_edge("start", "finish")
    child.add_edge("finish", "end")

    parent = LLMFlow("parent", state_type=_S, input_type=_I, output_type=_O)
    parent.subflow("run_child", child_flow=child)

    d = parent.to_dict()
    n = d["nodes"]["run_child"]
    assert n["type"] == "subflow"
    assert "child_flow_spec" in n
    assert n["child_flow_spec"]["name"] == "child"


def test_subflow_to_dict_omits_state_mapper_when_none():
    child = LLMFlow("child", state_type=_S)
    parent = LLMFlow("parent", state_type=_S)
    parent.subflow("run_child", child_flow=child)
    assert "state_mapper" not in parent.to_dict()["nodes"]["run_child"]


def test_unknown_node_type_raises():
    flow = LLMFlow("bad", state_type=_S)
    flow.nodes["oops"] = FlowNode(name="oops", type="bogus_type")
    with pytest.raises(ValueError):
        flow.to_dict()


def test_to_yaml_writes_valid_yaml(tmp_path):
    flow, _, _ = _make_step_flow()
    path = tmp_path / "exported.yaml"
    flow.to_yaml(path)
    assert path.exists()
    with open(path) as f:
        loaded = yaml.safe_load(f)
    assert loaded["name"] == "test_step_flow"
    assert loaded["nodes"]["prepare"]["function"] == "prepare"


def test_to_yaml_round_trip(tmp_path):
    flow, fr, sr = _make_step_flow()
    path = tmp_path / "roundtrip.yaml"
    flow.to_yaml(path)

    spec = load_workflow_spec(path)
    reloaded = WorkflowCompiler(fr, sr).compile(spec)
    engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path / "runs"))
    result = asyncio.run(engine.run(reloaded, input=_I(val="hello")))
    assert result.result == "HELLO"


def test_to_dict_round_trip_via_from_text(tmp_path):
    flow, fr, sr = _make_step_flow()
    d = flow.to_dict()

    yaml_str = yaml.dump(d, default_flow_style=False, sort_keys=False)
    spec = load_workflow_spec_from_text(yaml_str)
    reloaded = WorkflowCompiler(fr, sr).compile(spec)
    engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path / "runs"))
    result = asyncio.run(engine.run(reloaded, input=_I(val="world")))
    assert result.result == "WORLD"


def test_step_flow_to_dict_with_retries_and_timeout():
    flow = LLMFlow("test_rt", state_type=_S, output_type=_O)

    @flow.step(retries=2, timeout=5.0)
    async def work(ctx):
        return _O(result="ok")

    flow.add_edge("start", "work")
    flow.add_edge("work", "end")

    d = flow.to_dict()
    n = d["nodes"]["work"]
    assert n["retries"] == 2
    assert n["timeout"] == 5.0


def test_sequential_loop_to_dict_omits_defaults():
    flow = LLMFlow("test_seq_defaults", state_type=_S)

    async def a(ctx): None
    async def check(ctx): return True

    flow.sequential_loop("pipeline", steps=[{"name": "a", "fn": a}, {"name": "check", "fn": check}], check=1)

    n = flow.to_dict()["nodes"]["pipeline"]
    assert "max_iters" not in n
    assert "on_fail" not in n
