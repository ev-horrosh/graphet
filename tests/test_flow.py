from dataclasses import dataclass

from graphet import LLMFlow


@dataclass
class DemoState:
    value: str | None = None


def test_chain_registers_steps_and_edges():
    flow = LLMFlow(name="demo", state_type=DemoState)

    @flow.step()
    async def first(ctx):
        ctx.state.value = "first"

    @flow.step()
    async def second(ctx):
        ctx.state.value = "second"

    flow.chain("start", "first", "second", "end")

    assert sorted(flow.nodes.keys()) == ["first", "second"]
    assert [(edge.source, edge.destination) for edge in flow.edges] == [
        ("start", "first"),
        ("first", "second"),
        ("second", "end"),
    ]


def test_spread_and_join_register_nodes_with_serializable_metadata():
    flow = LLMFlow(name="demo", state_type=DemoState)

    @flow.step()
    async def branch_a(ctx):
        ctx.state.value = "a"

    @flow.step()
    async def branch_b(ctx):
        ctx.state.value = "b"

    def reduce_results(ctx, branch_results):
        ctx.state.value = str(len(branch_results))

    flow.spread(
        name="fan_out",
        branches={"a": "branch_a", "b": "branch_b"},
        join_to="fan_in",
    )
    flow.join(
        name="fan_in",
        branches=["a", "b"],
        reducer=reduce_results,
        policy="all_required",
        on_fail="end",
    )

    assert flow.nodes["fan_out"].type == "spread"
    assert flow.nodes["fan_in"].type == "join"

    description = flow.describe()
    assert description["nodes"]["fan_out"]["metadata"]["branches"] == {"a": "branch_a", "b": "branch_b"}
    assert description["nodes"]["fan_out"]["metadata"]["join_to"] == "fan_in"
    assert description["nodes"]["fan_in"]["metadata"]["reducer"] == "reduce_results"
    assert description["nodes"]["fan_in"]["metadata"]["policy"] == "all_required"


def test_extract_validate_repair_registers_serializable_metadata():
    flow = LLMFlow(name="demo", state_type=DemoState)

    async def extract_fields(ctx):
        ctx.state.value = "raw"

    async def validate_fields(ctx):
        return True

    async def repair_fields(ctx):
        ctx.state.value = "fixed"

    flow.extract_validate_repair(
        name="repair_loop",
        extract=extract_fields,
        validate=validate_fields,
        repair=repair_fields,
        max_iters=3,
        on_fail="end",
    )

    assert flow.nodes["repair_loop"].type == "extract_validate_repair"
    assert flow.describe()["nodes"]["repair_loop"]["metadata"] == {
        "extract": "extract_fields",
        "validate": "validate_fields",
        "repair": "repair_fields",
        "max_iters": 3,
        "on_fail": "end",
    }


def test_human_gate_registers_serializable_metadata():
    flow = LLMFlow(name="demo", state_type=DemoState)

    flow.human_gate(
        name="human_review",
        approve_to="send",
        reject_to="revise",
    )

    assert flow.nodes["human_review"].type == "human_gate"
    assert flow.describe()["nodes"]["human_review"]["metadata"] == {
        "approve_to": "send",
        "reject_to": "revise",
    }
