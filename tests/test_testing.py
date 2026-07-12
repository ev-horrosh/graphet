"""Tests for the FlowTestHarness."""

import asyncio
from dataclasses import dataclass

from graphet import FlowTestHarness, LLMFlow
from graphet.persistence import FilePersistence


@dataclass
class DemoInput:
    text: str


@dataclass
class DemoState:
    text: str | None = None


@dataclass
class DemoResult:
    text: str


def _make_linear_flow():
    flow = LLMFlow(
        name="linear_test",
        state_type=DemoState,
        input_type=DemoInput,
        output_type=DemoResult,
    )

    @flow.step()
    async def extract(ctx):
        ctx.state.text = ctx.inputs.text

    @flow.step()
    async def finish(ctx):
        return DemoResult(text=ctx.state.text or "")

    flow.chain("start", "extract", "finish", "end")
    return flow


def test_dry_run_returns_static_path(tmp_path):
    async def scenario():
        flow = _make_linear_flow()
        harness = FlowTestHarness(flow, persistence=FilePersistence(base_dir=tmp_path))
        path = await harness.dry_run()
        assert path == ["start", "extract", "finish", "end"]

    asyncio.run(scenario())


def test_run_captures_intermediate_snapshots(tmp_path):
    async def scenario():
        flow = _make_linear_flow()
        harness = FlowTestHarness(flow, persistence=FilePersistence(base_dir=tmp_path))
        result, snapshots = await harness.run(input=DemoInput(text="hello"))
        assert result.text == "hello"
        assert "extract" in snapshots
        assert "finish" in snapshots
        assert snapshots["extract"].text == "hello"
        assert snapshots["finish"].text == "hello"

    asyncio.run(scenario())


def test_run_with_initial_state_skips_seeding(tmp_path):
    async def scenario():
        flow = LLMFlow(
            name="initial_state_test",
            state_type=DemoState,
            output_type=DemoResult,
        )

        @flow.step()
        async def finish(ctx):
            return DemoResult(text=ctx.state.text or "")

        flow.chain("start", "finish", "end")

        harness = FlowTestHarness(
            flow,
            persistence=FilePersistence(base_dir=tmp_path),
            initial_state=DemoState(text="pre-seeded"),
        )
        result, snapshots = await harness.run()
        assert result.text == "pre-seeded"

    asyncio.run(scenario())


def test_dry_run_with_route_stops_at_first_edge(tmp_path):
    async def scenario():
        @dataclass
        class RouteState:
            category: str | None = None

        flow = LLMFlow(name="route_dry_run_test", state_type=RouteState)

        @flow.step(name="classify")
        async def classify(ctx):
            ctx.state.category = "a"

        @flow.step(name="handle_a")
        async def handle_a(ctx):
            pass

        flow.route(
            name="router",
            selector="state.category",
            routes={"a": "handle_a"},
        )
        flow.add_edges([
            ("start", "classify"),
            ("classify", "router"),
            ("router", "handle_a"),
            ("handle_a", "end"),
        ])

        harness = FlowTestHarness(flow, persistence=FilePersistence(base_dir=tmp_path))
        path = await harness.dry_run()
        assert "router" in path
        assert "handle_a" in path
        assert path[-1] == "end"

    asyncio.run(scenario())
