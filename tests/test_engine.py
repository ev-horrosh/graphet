import asyncio
import json
import pytest
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from graphet import LLMFlow, WorkflowEngine
from graphet.context import RuntimeStepContext
from graphet.node import FlowNode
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


def test_engine_runs_simple_flow_and_writes_run_files(tmp_path):
    async def scenario():
        flow = LLMFlow(
            name="demo_engine",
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

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=DemoInput(text="hello"))
        assert result.text == "hello"

        workflow_runs = list((tmp_path / "demo_engine").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]
        assert (run_dir / "workflow.json").exists()
        assert (run_dir / "input.json").exists()
        assert (run_dir / "state.json").exists()
        assert (run_dir / "output.json").exists()
        assert (run_dir / "events.jsonl").exists()

    asyncio.run(scenario())


def test_file_persistence_generates_unique_run_ids_with_same_timestamp(tmp_path):
    async def scenario():
        persistence = FilePersistence(base_dir=tmp_path)
        fixed_now = datetime(2026, 7, 3, 12, 0, 0, tzinfo=timezone.utc)

        with patch("graphet.persistence.file.datetime") as mock_datetime:
            mock_datetime.now.return_value = fixed_now
            first = await persistence.start_run("demo_engine", spec={"name": "demo"}, input_data={"text": "one"})
            second = await persistence.start_run("demo_engine", spec={"name": "demo"}, input_data={"text": "two"})

        assert first.run_id != second.run_id
        assert first.run_dir != second.run_dir
        assert first.run_dir.exists()
        assert second.run_dir.exists()

    asyncio.run(scenario())


def test_engine_executes_route_and_loop_nodes(tmp_path):
    async def scenario():
        @dataclass
        class RouteInput:
            email_body: str

        @dataclass
        class RouteState:
            category: str | None = None
            reply: str | None = None
            critique_calls: int = 0

        @dataclass
        class RouteResult:
            reply: str

        flow = LLMFlow(
            name="route_loop_engine",
            state_type=RouteState,
            input_type=RouteInput,
            output_type=RouteResult,
        )

        @flow.step(name="classify")
        async def classify(ctx):
            ctx.state.category = "lead"

        @flow.step(name="finish")
        async def finish(ctx):
            return RouteResult(reply=ctx.state.reply or "")

        async def draft(ctx):
            if ctx.state.reply is None:
                ctx.state.reply = f"draft:{ctx.inputs.email_body}"

        async def critique(ctx):
            ctx.state.critique_calls += 1
            return ctx.state.critique_calls >= 2

        async def revise(ctx):
            ctx.state.reply = f"revised:{ctx.state.reply}"

        flow.route(
            name="route_by_category",
            selector="state.category",
            routes={"lead": "review_loop"},
            fallback="finish",
        )
        flow.loop(
            name="review_loop",
            type="draft_critique_revise",
            draft=draft,
            critique=critique,
            revise=revise,
            max_iters=2,
            on_fail="finish",
        )
        flow.add_edges([
            ("start", "classify"),
            ("classify", "route_by_category"),
            ("review_loop", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=RouteInput(email_body="pricing"))
        assert result.reply == "revised:draft:pricing"

        workflow_runs = list((tmp_path / "route_loop_engine").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]
        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "route.selected" in event_types
        assert "loop.started" in event_types
        assert event_types.count("loop.iteration.started") == 2
        assert event_types.count("loop.iteration.finished") == 2
        assert event_types.count("loop.draft.started") == 1
        assert event_types.count("loop.draft.finished") == 1
        assert event_types.count("loop.critique.finished") == 2
        assert event_types.count("loop.revise.finished") == 1

        route_event = next(event for event in events if event["type"] == "route.selected")
        assert route_event["node"] == "route_by_category"
        assert route_event["payload"]["selected"] == "review_loop"
        assert route_event["payload"]["selector"] == "state.category"
        assert route_event["payload"]["value"] == "lead"

        iteration_events = [event for event in events if event["type"] == "loop.iteration.finished"]
        assert iteration_events[0]["payload"]["approved"] is False
        assert iteration_events[1]["payload"]["approved"] is True
        assert iteration_events[0]["payload"]["iteration"] == 1
        assert iteration_events[1]["payload"]["iteration"] == 2

    asyncio.run(scenario())


def test_runtime_loop_helper_emits_expected_audit_trail(tmp_path):
    async def scenario():
        from graphet.runtime.loops import run_draft_critique_revise_node

        @dataclass
        class LoopState:
            reply: str | None = None
            critique_calls: int = 0

        class FakeFlow:
            def next_nodes(self, source: str) -> list[str]:
                return ["finish"] if source == "review_loop" else []

        async def draft(ctx):
            ctx.state.reply = "draft"

        async def critique(ctx):
            ctx.state.critique_calls += 1
            return {"approved": ctx.state.critique_calls >= 2}

        async def revise(ctx):
            ctx.state.reply = f"revised:{ctx.state.reply}"

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run("loop_helper_engine", spec={"name": "loop_helper_engine"}, input_data={})
        node = FlowNode(
            name="review_loop",
            type="draft_critique_revise",
            metadata={
                "draft": draft,
                "critique": critique,
                "revise": revise,
                "max_iters": 2,
                "on_fail": "finish",
            },
        )
        ctx = RuntimeStepContext(state=LoopState(), flow=FakeFlow(), node_name="review_loop")

        result, next_node = await run_draft_critique_revise_node(
            persistence=persistence,
            flow=ctx.flow,
            node=node,
            ctx=ctx,
            run=run,
        )

        assert result is None
        assert next_node == "finish"
        assert ctx.state.reply == "revised:draft"

        events = [json.loads(line) for line in run.events_path.read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert event_types.count("loop.draft.started") == 1
        assert event_types.count("loop.critique.finished") == 2
        assert event_types.count("loop.revise.finished") == 1
        assert "loop.finished" in event_types

    asyncio.run(scenario())


def test_runtime_extract_validate_repair_helper_honors_on_fail(tmp_path):
    async def scenario():
        from graphet.runtime.loops import run_extract_validate_repair_node

        @dataclass
        class InvoiceState:
            invoice_id: str | None = None
            validation_calls: int = 0

        class FakeFlow:
            def next_nodes(self, source: str) -> list[str]:
                return ["finish"] if source == "repair_loop" else []

        async def extract_fields(ctx):
            ctx.state.invoice_id = "invoice-raw"

        async def validate_fields(ctx):
            ctx.state.validation_calls += 1
            return False

        async def repair_fields(ctx):
            ctx.state.invoice_id = f"invoice-fixed-{ctx.state.validation_calls}"

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run("repair_helper_engine", spec={"name": "repair_helper_engine"}, input_data={})
        node = FlowNode(
            name="repair_loop",
            type="extract_validate_repair",
            metadata={
                "extract": extract_fields,
                "validate": validate_fields,
                "repair": repair_fields,
                "max_iters": 2,
                "on_fail": "finish",
            },
        )
        ctx = RuntimeStepContext(state=InvoiceState(), flow=FakeFlow(), node_name="repair_loop")

        result, next_node = await run_extract_validate_repair_node(
            persistence=persistence,
            flow=ctx.flow,
            node=node,
            ctx=ctx,
            run=run,
        )

        assert result is None
        assert next_node == "finish"
        assert ctx.state.invoice_id == "invoice-fixed-1"
        assert ctx.state.validation_calls == 2

        events = [json.loads(line) for line in run.events_path.read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert event_types.count("extract_validate_repair.validation.finished") == 2
        assert event_types.count("extract_validate_repair.repair.finished") == 1
        assert "extract_validate_repair.max_iters_exceeded" in event_types

    asyncio.run(scenario())


def test_runtime_spread_and_join_helpers_preserve_branch_artifacts(tmp_path):
    async def scenario():
        from graphet.runtime.spreads import run_join_node, run_spread_node

        @dataclass
        class BranchState:
            text: str | None = None
            touches: int = 0
            outputs: list[str] | None = None

        class FakeFlow:
            def next_nodes(self, source: str) -> list[str]:
                return ["finish"] if source == "fan_in" else []

        async def execute_branch(flow, start_node, join_to, state, input, deps, run):
            state.touches += 1
            state.text = f"{start_node}:{state.text}"
            return f"result:{start_node}"

        def reduce_results(ctx, branch_results):
            ctx.state.outputs = [branch["state"].text for branch in branch_results]
            ctx.state.text = " | ".join(ctx.state.outputs)
            return ctx.state.text

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run("spread_helper_engine", spec={"name": "spread_helper_engine"}, input_data={})
        flow = FakeFlow()
        spread_node = FlowNode(
            name="fan_out",
            type="spread",
            metadata={"branches": {"fast": "branch_fast", "deep": "branch_deep"}, "join_to": "fan_in"},
        )
        join_node = FlowNode(
            name="fan_in",
            type="join",
            metadata={"branches": ["fast", "deep"], "policy": "all_required", "reducer": reduce_results},
        )
        base_state = BranchState(text="seed")
        pending_join_results: dict[str, list[dict[str, object]]] = {}

        spread_result, spread_next = await run_spread_node(
            persistence=persistence,
            flow=flow,
            node=spread_node,
            state=base_state,
            input=None,
            deps=None,
            run=run,
            pending_join_results=pending_join_results,
            execute_branch=execute_branch,
        )

        assert spread_result is None
        assert spread_next == "fan_in"
        assert base_state.text == "seed"
        assert base_state.touches == 0
        assert "fan_in" in pending_join_results
        assert len(pending_join_results["fan_in"]) == 2

        fast_state = next(branch["state"] for branch in pending_join_results["fan_in"] if branch["branch"] == "fast")
        deep_state = next(branch["state"] for branch in pending_join_results["fan_in"] if branch["branch"] == "deep")
        assert fast_state.text == "branch_fast:seed"
        assert deep_state.text == "branch_deep:seed"
        assert fast_state.touches == 1
        assert deep_state.touches == 1

        ctx = RuntimeStepContext(state=base_state, flow=flow, node_name="fan_in")
        join_result, join_next = await run_join_node(
            persistence=persistence,
            flow=flow,
            node=join_node,
            ctx=ctx,
            run=run,
            pending_join_results=pending_join_results,
        )

        assert join_result == "branch_fast:seed | branch_deep:seed"
        assert join_next == "finish"
        assert base_state.text == "branch_fast:seed | branch_deep:seed"
        assert base_state.outputs == ["branch_fast:seed", "branch_deep:seed"]
        assert "fan_in" not in pending_join_results

        events = [json.loads(line) for line in run.events_path.read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "spread.started" in event_types
        assert "spread.finished" in event_types
        assert event_types.count("spread.branch.started") == 2
        assert event_types.count("spread.branch.finished") == 2
        assert "join.started" in event_types
        assert "join.finished" in event_types

        fast_dir = run.branches_dir / "fast"
        deep_dir = run.branches_dir / "deep"
        assert json.loads((fast_dir / "state.json").read_text())["text"] == "branch_fast:seed"
        assert json.loads((deep_dir / "state.json").read_text())["text"] == "branch_deep:seed"
        assert json.loads((fast_dir / "output.json").read_text()) == "result:branch_fast"
        assert json.loads((deep_dir / "output.json").read_text()) == "result:branch_deep"

    asyncio.run(scenario())


def test_runtime_join_helper_preserves_pending_results_when_reducer_fails(tmp_path):
    async def scenario():
        from graphet.runtime.spreads import run_join_node

        @dataclass
        class BranchState:
            text: str | None = None

        class FakeFlow:
            def next_nodes(self, source: str) -> list[str]:
                return ["finish"] if source == "fan_in" else []

        def reducer(ctx, branch_results):
            raise ValueError("reducer exploded")

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run("join_failure_engine", spec={"name": "join_failure_engine"}, input_data={})
        flow = FakeFlow()
        join_node = FlowNode(
            name="fan_in",
            type="join",
            metadata={"branches": ["fast", "deep"], "policy": "all_required", "reducer": reducer},
        )
        ctx = RuntimeStepContext(state=BranchState(text="seed"), flow=flow, node_name="fan_in")
        pending_join_results = {
            "fan_in": [
                {"branch": "fast", "start": "branch_fast", "state": BranchState(text="fast:seed"), "result": "result:branch_fast"},
                {"branch": "deep", "start": "branch_deep", "state": BranchState(text="deep:seed"), "result": "result:branch_deep"},
            ]
        }

        with pytest.raises(ValueError, match="reducer exploded"):
            await run_join_node(
                persistence=persistence,
                flow=flow,
                node=join_node,
                ctx=ctx,
                run=run,
                pending_join_results=pending_join_results,
            )

        assert "fan_in" in pending_join_results
        assert len(pending_join_results["fan_in"]) == 2

        events = [json.loads(line) for line in run.events_path.read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "join.started" in event_types
        assert "join.failed" in event_types
        assert "join.finished" not in event_types
        failed_event = next(event for event in events if event["type"] == "join.failed")
        assert failed_event["payload"]["error"] == "reducer exploded"

    asyncio.run(scenario())


def test_runtime_spread_helper_emits_failure_events_when_branch_raises(tmp_path):
    async def scenario():
        from graphet.runtime.spreads import run_spread_node

        @dataclass
        class BranchState:
            text: str | None = None
            touches: int = 0

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run("spread_failure_engine", spec={"name": "spread_failure_engine"}, input_data={})
        spread_node = FlowNode(
            name="fan_out",
            type="spread",
            metadata={"branches": {"fast": "branch_fast", "deep": "branch_deep"}, "join_to": "fan_in"},
        )
        base_state = BranchState(text="seed")
        pending_join_results: dict[str, list[dict[str, object]]] = {}

        async def execute_branch(flow, start_node, join_to, state, input, deps, run):
            state.touches += 1
            state.text = f"{start_node}:{state.text}"
            if start_node == "branch_deep":
                raise ValueError("branch_deep exploded")
            return f"result:{start_node}"

        with pytest.raises(ValueError, match="branch_deep exploded"):
            await run_spread_node(
                persistence=persistence,
                flow=object(),
                node=spread_node,
                state=base_state,
                input=None,
                deps=None,
                run=run,
                pending_join_results=pending_join_results,
                execute_branch=execute_branch,
            )

        assert base_state.text == "seed"
        assert base_state.touches == 0
        assert "fan_in" not in pending_join_results

        events = [json.loads(line) for line in run.events_path.read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "spread.started" in event_types
        assert "spread.branch.failed" in event_types
        assert "spread.failed" in event_types
        assert "spread.finished" not in event_types
        failed_branch_event = next(event for event in events if event["type"] == "spread.branch.failed")
        assert failed_branch_event["payload"]["branch"] == "deep"
        assert failed_branch_event["payload"]["error"] == "branch_deep exploded"
        spread_failed_event = next(event for event in events if event["type"] == "spread.failed")
        assert spread_failed_event["payload"]["join_to"] == "fan_in"
        assert spread_failed_event["payload"]["error_type"] == "ValueError"

        fast_dir = run.branches_dir / "fast"
        deep_dir = run.branches_dir / "deep"
        assert (fast_dir / "state.json").exists()
        assert (fast_dir / "output.json").exists()
        assert not (deep_dir / "state.json").exists()
        assert not (deep_dir / "output.json").exists()

    asyncio.run(scenario())


def test_engine_executes_spread_and_join_with_branch_local_state(tmp_path):
    async def scenario():
        @dataclass
        class BranchInput:
            text: str

        @dataclass
        class BranchState:
            text: str | None = None
            outputs: list[str] | None = None
            branch_touches: int = 0

        @dataclass
        class BranchResult:
            text: str

        flow = LLMFlow(
            name="spread_join_engine",
            state_type=BranchState,
            input_type=BranchInput,
            output_type=BranchResult,
        )

        @flow.step(name="prepare")
        async def prepare(ctx):
            ctx.state.text = ctx.inputs.text

        branch_started: set[str] = set()
        both_started = asyncio.Event()

        @flow.step(name="branch_fast")
        async def branch_fast(ctx):
            branch_started.add("fast")
            if len(branch_started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=0.05)
            ctx.state.branch_touches += 1
            ctx.state.text = f"fast:{ctx.state.text}"

        @flow.step(name="branch_deep")
        async def branch_deep(ctx):
            branch_started.add("deep")
            if len(branch_started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=0.05)
            ctx.state.branch_touches += 1
            ctx.state.text = f"deep:{ctx.state.text}"

        def reduce_results(ctx, branch_results):
            ctx.state.outputs = [branch["state"].text for branch in branch_results]
            ctx.state.text = " | ".join(ctx.state.outputs)

        @flow.step(name="finish")
        async def finish(ctx):
            return BranchResult(text=ctx.state.text or "")

        flow.spread(
            name="fan_out",
            branches={"fast": "branch_fast", "deep": "branch_deep"},
            join_to="fan_in",
        )
        flow.join(
            name="fan_in",
            branches=["fast", "deep"],
            reducer=reduce_results,
        )
        flow.add_edges([
            ("start", "prepare"),
            ("prepare", "fan_out"),
            ("fan_in", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=BranchInput(text="seed"))
        assert result.text == "fast:seed | deep:seed"

        workflow_runs = list((tmp_path / "spread_join_engine").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]
        state = json.loads((run_dir / "state.json").read_text())
        assert state["text"] == "fast:seed | deep:seed"
        assert state["outputs"] == ["fast:seed", "deep:seed"]
        assert state["branch_touches"] == 0

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "spread.started" in event_types
        assert "spread.finished" in event_types
        assert event_types.count("spread.branch.started") == 2
        assert event_types.count("spread.branch.finished") == 2
        assert "join.started" in event_types
        assert "join.finished" in event_types

        branches_dir = run_dir / "branches"
        assert branches_dir.exists()
        fast_dir = branches_dir / "fast"
        deep_dir = branches_dir / "deep"
        assert (fast_dir / "state.json").exists()
        assert (deep_dir / "state.json").exists()
        assert (fast_dir / "output.json").exists()
        assert (deep_dir / "output.json").exists()

        fast_state = json.loads((fast_dir / "state.json").read_text())
        deep_state = json.loads((deep_dir / "state.json").read_text())
        assert fast_state["text"] == "fast:seed"
        assert deep_state["text"] == "deep:seed"
        assert fast_state["branch_touches"] == 1
        assert deep_state["branch_touches"] == 1

        fast_meta = json.loads((fast_dir / "branch.json").read_text())
        deep_meta = json.loads((deep_dir / "branch.json").read_text())
        assert fast_meta["branch"] == "fast"
        assert fast_meta["join_to"] == "fan_in"
        assert deep_meta["branch"] == "deep"
        assert deep_meta["join_to"] == "fan_in"

    asyncio.run(scenario())


def test_engine_executes_extract_validate_repair_node(tmp_path):
    async def scenario():
        @dataclass
        class InvoiceInput:
            text: str

        @dataclass
        class InvoiceState:
            invoice_id: str | None = None
            valid: bool = False
            validation_calls: int = 0

        @dataclass
        class InvoiceResult:
            invoice_id: str

        flow = LLMFlow(
            name="extract_validate_repair_engine",
            state_type=InvoiceState,
            input_type=InvoiceInput,
            output_type=InvoiceResult,
        )

        async def extract_fields(ctx):
            ctx.state.invoice_id = "invoice-raw"

        async def validate_fields(ctx):
            ctx.state.validation_calls += 1
            return {"valid": ctx.state.validation_calls >= 2}

        async def repair_fields(ctx):
            ctx.state.invoice_id = "invoice-fixed"

        @flow.step(name="finish")
        async def finish(ctx):
            return InvoiceResult(invoice_id=ctx.state.invoice_id or "")

        flow.extract_validate_repair(
            name="repair_loop",
            extract=extract_fields,
            validate=validate_fields,
            repair=repair_fields,
            max_iters=2,
            on_fail="finish",
        )
        flow.add_edges([
            ("start", "repair_loop"),
            ("repair_loop", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=InvoiceInput(text="messy invoice"))
        assert result.invoice_id == "invoice-fixed"

        workflow_runs = list((tmp_path / "extract_validate_repair_engine").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]
        state = json.loads((run_dir / "state.json").read_text())
        assert state["invoice_id"] == "invoice-fixed"
        assert state["validation_calls"] == 2

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "extract_validate_repair.started" in event_types
        assert "extract_validate_repair.extract.finished" in event_types
        assert event_types.count("extract_validate_repair.validation.finished") == 2
        assert event_types.count("extract_validate_repair.repair.finished") == 1
        assert "extract_validate_repair.finished" in event_types

    asyncio.run(scenario())


def test_runtime_human_gate_helpers_pause_and_resume_with_artifacts(tmp_path):
    async def scenario():
        from graphet.runtime.human_gates import HumanGatePause, resume_human_gate, run_human_gate_node

        @dataclass
        class ReviewInput:
            text: str

        @dataclass
        class ReviewState:
            draft: str | None = None
            approved: bool = False
            sent: str | None = None

        @dataclass
        class ReviewResult:
            text: str

        flow = LLMFlow(
            name="human_gate_helper_engine",
            state_type=ReviewState,
            input_type=ReviewInput,
            output_type=ReviewResult,
        )

        @flow.step(name="send_reply")
        async def send_reply(ctx):
            ctx.state.approved = True
            ctx.state.sent = ctx.state.draft
            return ReviewResult(text=ctx.state.sent or "")

        flow.human_gate(
            name="human_review",
            approve_to="send_reply",
            reject_to=None,
        )
        flow.add_edges([
            ("start", "human_review"),
            ("send_reply", "end"),
        ])

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run(
            workflow_name=flow.name,
            spec=flow.describe(),
            input_data=ReviewInput(text="hello"),
        )
        state = ReviewState(draft="draft:hello")
        await persistence.save_state(run, state)
        node = flow.nodes["human_review"]
        ctx = RuntimeStepContext(state=state, deps=None, inputs=ReviewInput(text="hello"), flow=flow, node_name="human_review")

        with pytest.raises(HumanGatePause):
            await run_human_gate_node(
                persistence=persistence,
                node=node,
                ctx=ctx,
                run=run,
            )

        gate = json.loads((run.human_gates_dir / "human_review" / "gate.json").read_text())
        assert gate["status"] == "waiting"
        assert gate["approve_to"] == "send_reply"
        assert gate["state"]["draft"] == "draft:hello"

        async def execute_session(*, flow, run, state, input, deps, start_node):
            assert start_node == "send_reply"
            assert input.text == "hello"
            assert state.draft == "reviewed:hello"
            state.approved = True
            state.sent = state.draft
            await persistence.save_state(run, state)
            result = ReviewResult(text=state.sent or "")
            await persistence.save_output(run, result)
            return result

        result = await resume_human_gate(
            persistence=persistence,
            flow=flow,
            run_id=run.run_id,
            node_name="human_review",
            decision="approve",
            edited_state={"draft": "reviewed:hello", "approved": False, "sent": None},
            deps=None,
            execute_session=execute_session,
        )
        assert result.text == "reviewed:hello"

        gate = json.loads((run.human_gates_dir / "human_review" / "gate.json").read_text())
        assert gate["status"] == "approved"
        assert gate["decision"] == "approve"

        events = [json.loads(line) for line in run.events_path.read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "human_gate.waiting" in event_types
        assert "human_gate.edited" in event_types
        assert "human_gate.approved" in event_types
        assert "workflow.resumed" in event_types

    asyncio.run(scenario())


def test_runtime_resume_human_gate_rejects_malformed_gate_artifact(tmp_path):
    async def scenario():
        from graphet.runtime.human_gates import resume_human_gate

        @dataclass
        class ReviewInput:
            text: str

        @dataclass
        class ReviewState:
            draft: str | None = None

        flow = LLMFlow(
            name="human_gate_malformed_engine",
            state_type=ReviewState,
            input_type=ReviewInput,
            output_type=None,
        )
        flow.human_gate(name="human_review", approve_to="end", reject_to=None)
        flow.add_edges([("start", "human_review")])

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run(workflow_name=flow.name, spec=flow.describe(), input_data=ReviewInput(text="hello"))
        await persistence.save_state(run, ReviewState(draft="draft:hello"))
        gate_dir = run.human_gates_dir / "human_review"
        gate_dir.mkdir(parents=True, exist_ok=True)
        (gate_dir / "gate.json").write_text(json.dumps({"node": "human_review", "status": "waiting"}))

        async def execute_session(**kwargs):
            raise AssertionError("execute_session should not be called for malformed gate artifacts")

        with pytest.raises(RuntimeError, match="Invalid human gate artifact"):
            await resume_human_gate(
                persistence=persistence,
                flow=flow,
                run_id=run.run_id,
                node_name="human_review",
                decision="approve",
                edited_state=None,
                deps=None,
                execute_session=execute_session,
            )

    asyncio.run(scenario())


def test_runtime_resume_human_gate_rejects_stale_gate_artifact(tmp_path):
    async def scenario():
        from graphet.runtime.human_gates import resume_human_gate

        @dataclass
        class ReviewInput:
            text: str

        @dataclass
        class ReviewState:
            draft: str | None = None

        flow = LLMFlow(
            name="human_gate_stale_engine",
            state_type=ReviewState,
            input_type=ReviewInput,
            output_type=None,
        )
        flow.human_gate(name="human_review", approve_to="end", reject_to=None)
        flow.add_edges([("start", "human_review")])

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run(workflow_name=flow.name, spec=flow.describe(), input_data=ReviewInput(text="hello"))
        await persistence.save_state(run, ReviewState(draft="draft:hello"))
        await persistence.save_human_gate_artifact(
            run,
            "human_review",
            approve_to="end",
            reject_to=None,
            state=ReviewState(draft="draft:hello"),
            status="approved",
            decision="approve",
        )

        async def execute_session(**kwargs):
            raise AssertionError("execute_session should not be called for stale gate artifacts")

        with pytest.raises(RuntimeError, match="is not waiting"):
            await resume_human_gate(
                persistence=persistence,
                flow=flow,
                run_id=run.run_id,
                node_name="human_review",
                decision="approve",
                edited_state=None,
                deps=None,
                execute_session=execute_session,
            )

    asyncio.run(scenario())


def test_runtime_resume_human_gate_rejects_without_reject_to(tmp_path):
    async def scenario():
        from graphet.runtime.human_gates import resume_human_gate

        @dataclass
        class ReviewInput:
            text: str

        @dataclass
        class ReviewState:
            draft: str | None = None

        flow = LLMFlow(
            name="human_gate_reject_without_target_engine",
            state_type=ReviewState,
            input_type=ReviewInput,
            output_type=None,
        )
        flow.human_gate(name="human_review", approve_to="end", reject_to=None)
        flow.add_edges([("start", "human_review")])

        persistence = FilePersistence(base_dir=tmp_path)
        run = await persistence.start_run(workflow_name=flow.name, spec=flow.describe(), input_data=ReviewInput(text="hello"))
        await persistence.save_state(run, ReviewState(draft="draft:hello"))
        await persistence.save_human_gate_artifact(
            run,
            "human_review",
            approve_to="end",
            reject_to=None,
            state=ReviewState(draft="draft:hello"),
            status="waiting",
        )

        async def execute_session(**kwargs):
            raise AssertionError("execute_session should not be called when reject_to is missing")

        with pytest.raises(RuntimeError, match="cannot reject without reject_to"):
            await resume_human_gate(
                persistence=persistence,
                flow=flow,
                run_id=run.run_id,
                node_name="human_review",
                decision="reject",
                edited_state=None,
                deps=None,
                execute_session=execute_session,
            )

    asyncio.run(scenario())


def test_engine_pauses_at_human_gate_and_writes_waiting_artifacts(tmp_path):
    async def scenario():
        @dataclass
        class ReviewInput:
            text: str

        @dataclass
        class ReviewState:
            draft: str | None = None
            approved: bool = False

        @dataclass
        class ReviewResult:
            text: str

        flow = LLMFlow(
            name="human_gate_engine",
            state_type=ReviewState,
            input_type=ReviewInput,
            output_type=ReviewResult,
        )

        @flow.step(name="draft_reply")
        async def draft_reply(ctx):
            ctx.state.draft = f"draft:{ctx.inputs.text}"

        @flow.step(name="send_reply")
        async def send_reply(ctx):
            ctx.state.approved = True
            return ReviewResult(text=ctx.state.draft or "")

        flow.human_gate(
            name="human_review",
            approve_to="send_reply",
            reject_to="draft_reply",
        )
        flow.add_edges([
            ("start", "draft_reply"),
            ("draft_reply", "human_review"),
            ("send_reply", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=ReviewInput(text="hello"))
        assert result is None

        workflow_runs = list((tmp_path / "human_gate_engine").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]

        state = json.loads((run_dir / "state.json").read_text())
        assert state["draft"] == "draft:hello"
        assert state["approved"] is False
        assert not (run_dir / "output.json").exists()

        gate_dir = run_dir / "human_gates" / "human_review"
        assert (gate_dir / "gate.json").exists()
        gate = json.loads((gate_dir / "gate.json").read_text())
        assert gate["node"] == "human_review"
        assert gate["status"] == "waiting"
        assert gate["approve_to"] == "send_reply"
        assert gate["reject_to"] == "draft_reply"
        assert gate["state"]["draft"] == "draft:hello"

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "human_gate.waiting" in event_types
        assert "workflow.waiting" in event_types
        assert "workflow.finished" not in event_types

    asyncio.run(scenario())


def test_engine_can_resume_human_gate_on_approve_and_reject_with_edit(tmp_path):
    async def scenario():
        @dataclass
        class ReviewInput:
            text: str

        @dataclass
        class ReviewState:
            draft: str | None = None
            sent: str | None = None
            approvals: int = 0
            revisions: int = 0

        @dataclass
        class ReviewResult:
            text: str

        flow = LLMFlow(
            name="human_gate_resume_engine",
            state_type=ReviewState,
            input_type=ReviewInput,
            output_type=ReviewResult,
        )

        @flow.step(name="draft_reply")
        async def draft_reply(ctx):
            ctx.state.revisions += 1
            if ctx.state.draft is None:
                ctx.state.draft = f"draft:{ctx.inputs.text}"
            else:
                ctx.state.draft = f"redraft:{ctx.state.draft}"

        @flow.step(name="send_reply")
        async def send_reply(ctx):
            ctx.state.approvals += 1
            ctx.state.sent = ctx.state.draft
            return ReviewResult(text=ctx.state.sent or "")

        flow.human_gate(
            name="human_review",
            approve_to="send_reply",
            reject_to="draft_reply",
        )
        flow.add_edges([
            ("start", "draft_reply"),
            ("draft_reply", "human_review"),
            ("send_reply", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        first_result = await engine.run(flow, input=ReviewInput(text="hello"))
        assert first_result is None

        workflow_runs = sorted((tmp_path / "human_gate_resume_engine").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]

        reject_result = await engine.resume_human_gate(
            flow,
            run_dir.name,
            node_name="human_review",
            decision="reject",
            edited_state={"draft": "edited:hello", "sent": None, "approvals": 0, "revisions": 1},
        )
        assert reject_result is None

        reject_state = json.loads((run_dir / "state.json").read_text())
        assert reject_state["draft"] == "redraft:edited:hello"
        assert reject_state["revisions"] == 2
        assert reject_state["approvals"] == 0

        approve_result = await engine.resume_human_gate(
            flow,
            run_dir.name,
            node_name="human_review",
            decision="approve",
        )
        assert approve_result.text == "redraft:edited:hello"

        final_state = json.loads((run_dir / "state.json").read_text())
        assert final_state["sent"] == "redraft:edited:hello"
        assert final_state["approvals"] == 1

        output = json.loads((run_dir / "output.json").read_text())
        assert output["text"] == "redraft:edited:hello"

        gate = json.loads((run_dir / "human_gates" / "human_review" / "gate.json").read_text())
        assert gate["status"] == "approved"
        assert gate["decision"] == "approve"

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "human_gate.rejected" in event_types
        assert "human_gate.edited" in event_types
        assert "human_gate.approved" in event_types
        assert event_types.count("workflow.waiting") == 2
        assert "workflow.finished" in event_types

    asyncio.run(scenario())


# ------------------------------------------------------------------
# Feature 1: Crash Recovery & Resume
# ------------------------------------------------------------------

def test_checkpoint_written_after_each_node(tmp_path):
    async def scenario():
        flow = LLMFlow(name="checkpoint_test", state_type=DemoState, input_type=DemoInput, output_type=DemoResult)

        @flow.step()
        async def first(ctx):
            ctx.state.text = "first"

        @flow.step()
        async def second(ctx):
            ctx.state.text = f"{ctx.state.text}:second"

        @flow.step()
        async def finish(ctx):
            return DemoResult(text=ctx.state.text or "")

        flow.chain("start", "first", "second", "finish", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        await engine.run(flow, input=DemoInput(text="hello"))

        workflow_runs = list((tmp_path / "checkpoint_test").glob("run_*"))
        assert len(workflow_runs) == 1
        checkpoint_path = workflow_runs[0] / "checkpoint.json"
        assert checkpoint_path.exists()
        checkpoint = json.loads(checkpoint_path.read_text())
        assert checkpoint["status"] == "completed"
        assert checkpoint["last_node"] is None

        events = [json.loads(line) for line in (workflow_runs[0] / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "workflow.started" in event_types
        assert "workflow.finished" in event_types

    asyncio.run(scenario())


def test_resume_from_checkpoint(tmp_path):
    async def scenario():
        @dataclass
        class ResumeState:
            steps_done: list[str] = None

            def __post_init__(self):
                if self.steps_done is None:
                    self.steps_done = []

        class ResumeInput:
            pass

        flow = LLMFlow(name="resume_test", state_type=ResumeState, input_type=ResumeInput)

        @flow.step(name="step_a")
        async def step_a(ctx):
            ctx.state.steps_done.append("a")

        @flow.step(name="step_b")
        async def step_b(ctx):
            ctx.state.steps_done.append("b")

        @flow.step(name="step_c")
        async def step_c(ctx):
            ctx.state.steps_done.append("c")

        flow.chain("start", "step_a", "step_b", "step_c", "end")

        persistence = FilePersistence(base_dir=tmp_path)
        engine = WorkflowEngine(persistence=persistence)

        run = await persistence.start_run("resume_test", spec=flow.describe(), input_data=None)
        state = ResumeState()
        await persistence.save_state(run, state)
        await persistence.save_checkpoint(run, "step_b")

        result = await engine.resume(flow, run.run_id)
        assert result is None

        persisted_state = json.loads((run.run_dir / "state.json").read_text())
        assert persisted_state.get("steps_done") == ["c"]

    asyncio.run(scenario())


def test_resume_completed_run_raises_error(tmp_path):
    async def scenario():
        flow = LLMFlow(name="resume_completed_test", state_type=DemoState)
        persistence = FilePersistence(base_dir=tmp_path)
        engine = WorkflowEngine(persistence=persistence)

        run = await persistence.start_run("resume_completed_test", spec=flow.describe(), input_data=None)
        await persistence.mark_completed(run)

        with pytest.raises(RuntimeError, match="already completed"):
            await engine.resume(flow, run.run_dir)

    asyncio.run(scenario())


def test_resume_no_checkpoint_raises_error(tmp_path):
    async def scenario():
        flow = LLMFlow(name="resume_no_checkpoint_test", state_type=DemoState)
        persistence = FilePersistence(base_dir=tmp_path)
        engine = WorkflowEngine(persistence=persistence)

        run = await persistence.start_run("resume_no_checkpoint_test", spec=flow.describe(), input_data=None)

        with pytest.raises(RuntimeError, match="No checkpoint"):
            await engine.resume(flow, run.run_dir)

    asyncio.run(scenario())


def test_idempotent_step_skipped_on_resume(tmp_path):
    async def scenario():
        @dataclass
        class IdempotentState:
            charge_calls: int = 0
            enriched: bool = False

        flow = LLMFlow(name="idempotent_test", state_type=IdempotentState)

        @flow.step(name="enrich")
        async def enrich(ctx):
            ctx.state.enriched = True

        @flow.step(name="charge", idempotent=True)
        async def charge(ctx):
            ctx.state.charge_calls += 1

        @flow.step(name="notify")
        async def notify(ctx):
            pass

        flow.chain("start", "enrich", "charge", "notify", "end")

        persistence = FilePersistence(base_dir=tmp_path)
        engine = WorkflowEngine(persistence=persistence)

        run = await persistence.start_run("idempotent_test", spec=flow.describe(), input_data=None)
        state = IdempotentState(enriched=True, charge_calls=1)
        await persistence.save_state(run, state)
        await persistence.save_checkpoint(run, "charge", pre_execution=True)

        result = await engine.resume(flow, run.run_id)
        assert result is None
        assert state.charge_calls == 1
        assert state.enriched is True

    asyncio.run(scenario())


# ------------------------------------------------------------------
# Feature 2: Sequential Loop
# ------------------------------------------------------------------

def test_sequential_loop_completes_when_check_approves(tmp_path):
    async def scenario():
        @dataclass
        class LoopState:
            draft: str | None = None
            validate_count: int = 0
            enrich_count: int = 0

        flow = LLMFlow(name="sequential_loop_test", state_type=LoopState)

        async def draft(ctx):
            ctx.state.draft = "initial"

        async def validate(ctx):
            ctx.state.validate_count += 1
            return ctx.state.validate_count >= 1

        async def enrich(ctx):
            ctx.state.enrich_count += 1
            ctx.state.draft = f"enriched:{ctx.state.draft}"

        @flow.step(name="finish")
        async def finish(ctx):
            pass

        flow.sequential_loop(
            name="pipeline",
            steps=[
                {"name": "draft", "fn": draft},
                {"name": "validate", "fn": validate},
                {"name": "enrich", "fn": enrich},
            ],
            check=1,
            max_iters=2,
            on_fail="finish",
        )
        flow.add_edges([("start", "pipeline"), ("pipeline", "finish"), ("finish", "end")])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)
        assert result is None

        workflow_runs = list((tmp_path / "sequential_loop_test").glob("run_*"))
        assert len(workflow_runs) == 1
        persisted_state = json.loads((workflow_runs[0] / "state.json").read_text())
        assert persisted_state.get("validate_count") == 1
        assert persisted_state.get("enrich_count") == 0

    asyncio.run(scenario())


def test_sequential_loop_retries_and_hits_max_iters(tmp_path):
    async def scenario():
        @dataclass
        class LoopState:
            draft: str | None = None
            validate_count: int = 0
            revise_count: int = 0

        flow = LLMFlow(name="sequential_loop_max_iters_test", state_type=LoopState)

        async def draft(ctx):
            ctx.state.draft = "initial"

        async def validate(ctx):
            ctx.state.validate_count += 1
            return False

        async def revise(ctx):
            ctx.state.revise_count += 1
            ctx.state.draft = f"revised:{ctx.state.draft}"

        @flow.step(name="fallback")
        async def fallback(ctx):
            ctx.state.draft = f"fallback:{ctx.state.draft}"

        flow.sequential_loop(
            name="pipeline",
            steps=[
                {"name": "draft", "fn": draft},
                {"name": "validate", "fn": validate},
                {"name": "revise", "fn": revise},
            ],
            check=1,
            max_iters=2,
            on_fail="fallback",
        )
        flow.add_edges([("start", "pipeline"), ("pipeline", "fallback"), ("fallback", "end")])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)
        assert result is None

        workflow_runs = list((tmp_path / "sequential_loop_max_iters_test").glob("run_*"))
        assert len(workflow_runs) == 1
        persisted_state = json.loads((workflow_runs[0] / "state.json").read_text())
        assert persisted_state.get("draft") == "fallback:revised:initial"
        assert persisted_state.get("validate_count") == 2
        assert persisted_state.get("revise_count") == 1

    asyncio.run(scenario())


# ------------------------------------------------------------------
# Feature 3: Orchestrator-Worker
# ------------------------------------------------------------------

def test_orchestrator_worker_basic(tmp_path):
    async def scenario():
        from graphet.runtime.orchestrator import Subtask, WorkerResult

        @dataclass
        class OWState:
            outputs: list[str] = None
            worker_results: list = None

            def __post_init__(self):
                if self.outputs is None:
                    self.outputs = []

        flow = LLMFlow(name="orchestrator_test", state_type=OWState)

        async def planner(ctx):
            return [
                Subtask(id="1", description="task one"),
                Subtask(id="2", description="task two"),
            ]

        async def worker(ctx, subtask):
            return f"done:{subtask.description}"

        async def synthesizer(ctx, results):
            ctx.state.outputs = [r.output for r in results]
            return ", ".join(ctx.state.outputs)

        @flow.step(name="finish")
        async def finish(ctx):
            return ", ".join(ctx.state.outputs)

        flow.orchestrator_worker(
            name="research",
            orchestrator=planner,
            worker=worker,
            synthesizer=synthesizer,
            max_workers=2,
        )
        flow.add_edges([("start", "research"), ("research", "finish"), ("finish", "end")])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)
        assert result == "done:task one, done:task two"

        workflow_runs = list((tmp_path / "orchestrator_test").glob("run_*"))
        assert len(workflow_runs) == 1
        events = [json.loads(line) for line in (workflow_runs[0] / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "orchestrator.started" in event_types
        assert "orchestrator.plan" in event_types
        assert "orchestrator.worker.started" in event_types
        assert "orchestrator.worker.finished" in event_types
        assert "orchestrator.finished" in event_types

    asyncio.run(scenario())


def test_orchestrator_worker_without_synthesizer_stores_results_on_state(tmp_path):
    async def scenario():
        from graphet.runtime.orchestrator import Subtask

        @dataclass
        class OWState:
            worker_results: list = None

        flow = LLMFlow(name="orchestrator_no_synth_test", state_type=OWState)

        async def planner(ctx):
            return [Subtask(id="1", description="single")]

        async def worker(ctx, subtask):
            return f"result:{subtask.id}"

        @flow.step(name="finish")
        async def finish(ctx):
            return ctx.state.worker_results

        flow.orchestrator_worker(
            name="research",
            orchestrator=planner,
            worker=worker,
        )
        flow.add_edges([("start", "research"), ("research", "finish"), ("finish", "end")])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)

        assert len(result) == 1
        assert result[0].output == "result:1"
        assert result[0].error is None

    asyncio.run(scenario())


def test_orchestrator_worker_with_failures_routes_to_on_fail(tmp_path):
    async def scenario():
        from graphet.runtime.orchestrator import Subtask

        @dataclass
        class OWState:
            worker_results: list = None
            failed: bool = False

        flow = LLMFlow(name="orchestrator_fail_test", state_type=OWState)

        async def planner(ctx):
            return [
                Subtask(id="1", description="good"),
                Subtask(id="2", description="bad"),
            ]

        async def worker(ctx, subtask):
            if subtask.id == "2":
                raise ValueError("worker failed")
            return f"ok:{subtask.id}"

        @flow.step(name="fallback")
        async def fallback(ctx):
            ctx.state.failed = True
            return ctx.state.worker_results

        flow.orchestrator_worker(
            name="research",
            orchestrator=planner,
            worker=worker,
            on_fail="fallback",
        )
        flow.add_edges([("start", "research"), ("research", "fallback"), ("fallback", "end")])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)

        workflow_runs = list((tmp_path / "orchestrator_fail_test").glob("run_*"))
        assert len(workflow_runs) == 1
        persisted_state = json.loads((workflow_runs[0] / "state.json").read_text())
        assert persisted_state.get("failed") is True
        assert len(result) == 2
        error_result = next(r for r in result if r.subtask_id == "2")
        assert error_result.error is not None

    asyncio.run(scenario())


# ------------------------------------------------------------------
# Feature 5: Step retry & timeout
# ------------------------------------------------------------------

def test_step_retries_on_failure_and_succeeds(tmp_path):
    async def scenario():
        @dataclass
        class RetryState:
            attempts: int = 0

        flow = LLMFlow(name="retry_success_test", state_type=RetryState)

        @flow.step(name="flaky", retries=2)
        async def flaky(ctx):
            ctx.state.attempts += 1
            if ctx.state.attempts < 3:
                raise ValueError(f"attempt {ctx.state.attempts} failed")
            return "ok"

        flow.chain("start", "flaky", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)
        assert result == "ok"

        workflow_runs = list((tmp_path / "retry_success_test").glob("run_*"))
        assert len(workflow_runs) == 1
        persisted_state = json.loads((workflow_runs[0] / "state.json").read_text())
        assert persisted_state.get("attempts") == 3

        events = [json.loads(line) for line in (workflow_runs[0] / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert event_types.count("step.retry") == 2
        assert event_types.count("step.retried") == 1

    asyncio.run(scenario())


def test_step_retries_exhausted_raises(tmp_path):
    async def scenario():
        @dataclass
        class RetryState:
            attempts: int = 0

        flow = LLMFlow(name="retry_exhausted_test", state_type=RetryState)

        @flow.step(name="always_fail", retries=1)
        async def always_fail(ctx):
            ctx.state.attempts += 1
            raise ValueError("permanent failure")

        flow.chain("start", "always_fail", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        with pytest.raises(ValueError):
            await engine.run(flow)

        workflow_runs = list((tmp_path / "retry_exhausted_test").glob("run_*"))
        assert len(workflow_runs) == 1

        events = [json.loads(line) for line in (workflow_runs[0] / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert event_types.count("step.retry") == 1
        assert "workflow.failed" in event_types

    asyncio.run(scenario())


def test_step_timeout_triggers_retry(tmp_path):
    async def scenario():
        @dataclass
        class TimeoutState:
            attempts: int = 0

        flow = LLMFlow(name="timeout_retry_test", state_type=TimeoutState)

        @flow.step(name="slow", retries=1, timeout=0.05)
        async def slow(ctx):
            ctx.state.attempts += 1
            import asyncio
            await asyncio.sleep(10)

        flow.chain("start", "slow", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        with pytest.raises(TimeoutError):
            await engine.run(flow)

        workflow_runs = list((tmp_path / "timeout_retry_test").glob("run_*"))
        assert len(workflow_runs) == 1

        events = [json.loads(line) for line in (workflow_runs[0] / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert event_types.count("step.retry") == 1

    asyncio.run(scenario())


def test_step_no_retries_default_behavior(tmp_path):
    async def scenario():
        flow = LLMFlow(name="no_retry_default_test", state_type=DemoState)

        @flow.step()
        async def simple(ctx):
            return "done"

        flow.chain("start", "simple", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)
        assert result == "done"

        workflow_runs = list((tmp_path / "no_retry_default_test").glob("run_*"))
        assert len(workflow_runs) == 1
        events = [json.loads(line) for line in (workflow_runs[0] / "events.jsonl").read_text().splitlines()]
        event_types = [event["type"] for event in events]
        assert "step.retry" not in event_types
        assert "step.retried" not in event_types

    asyncio.run(scenario())


# ------------------------------------------------------------------
# Feature 6: Flow composition (subflow)
# ------------------------------------------------------------------

def test_subflow_runs_and_merges_state(tmp_path):
    async def scenario():
        @dataclass
        class ParentState:
            text: str = ""
            child_output: str | None = None
            own_field: str = "parent"

        @dataclass
        class ChildState:
            text: str = ""
            child_output: str | None = None

        @dataclass
        class ChildInput:
            text: str

        child = LLMFlow(name="child", state_type=ChildState, input_type=ChildInput)

        @child.step()
        async def process(ctx):
            ctx.state.text = f"processed:{ctx.inputs.text}"
            ctx.state.child_output = ctx.state.text

        child.chain("start", "process", "end")

        parent = LLMFlow(name="parent", state_type=ParentState, input_type=ChildInput)

        @parent.step()
        async def prepare(ctx):
            pass

        parent.subflow(name="run_child", child_flow=child)

        @parent.step(name="finish")
        async def finish(ctx):
            return ctx.state.child_output

        parent.add_edges([
            ("start", "prepare"),
            ("prepare", "run_child"),
            ("run_child", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(parent, input=ChildInput(text="hello"))
        assert result == "processed:hello"

        workflow_runs = list((tmp_path / "parent").glob("run_*"))
        assert len(workflow_runs) == 1
        parent_run_dir = workflow_runs[0]
        parent_state = json.loads((parent_run_dir / "state.json").read_text())
        assert parent_state["own_field"] == "parent"

        child_ns_dir = parent_run_dir / "subflows" / "run_child"
        assert child_ns_dir.exists()
        child_flow_dirs = list(child_ns_dir.glob("parent.run_child/run_*"))
        assert len(child_flow_dirs) == 1
        child_state = json.loads((child_flow_dirs[0] / "state.json").read_text())
        assert child_state.get("child_output") == "processed:hello"

    asyncio.run(scenario())


def test_subflow_with_state_mapper(tmp_path):
    async def scenario():
        @dataclass
        class ParentState:
            text: str = ""
            child_output: str | None = None

        @dataclass
        class ChildState:
            text: str = ""

        child = LLMFlow(name="child_mapper", state_type=ChildState)

        @child.step()
        async def upper(ctx):
            ctx.state.text = ctx.state.text.upper()

        child.chain("start", "upper", "end")

        async def mapper(parent_ctx, child_state):
            child_state.text = parent_ctx.state.text

        parent = LLMFlow(name="parent_mapper", state_type=ParentState)

        @parent.step()
        async def init(ctx):
            ctx.state.text = "hello"

        parent.subflow(name="run_child", child_flow=child, state_mapper=mapper)

        @parent.step(name="finish")
        async def finish(ctx):
            return ctx.state.text

        parent.add_edges([
            ("start", "init"),
            ("init", "run_child"),
            ("run_child", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(parent)
        assert result == "HELLO"

        workflow_runs = list((tmp_path / "parent_mapper").glob("run_*"))
        assert len(workflow_runs) == 1
        parent_state = json.loads((workflow_runs[0] / "state.json").read_text())
        assert parent_state["text"] == "HELLO"

    asyncio.run(scenario())


def test_subflow_inside_spread_branch(tmp_path):
    async def scenario():
        @dataclass
        class BranchState:
            text: str = ""
            outputs: list[str] | None = None

        @dataclass
        class ChildState:
            text: str = ""

        child = LLMFlow(name="child_spread", state_type=ChildState)

        @child.step()
        async def transform(ctx):
            ctx.state.text = ctx.state.text.upper()

        child.chain("start", "transform", "end")

        flow = LLMFlow(
            name="subflow_in_spread_test",
            state_type=BranchState,
        )

        @flow.step(name="prepare")
        async def prepare(ctx):
            ctx.state.text = "seed"

        @flow.step(name="branch_a")
        async def branch_a(ctx):
            ctx.state.text = f"a:{ctx.state.text}"

        def reduce_results(ctx, branch_results):
            ctx.state.outputs = [b["state"].text for b in branch_results]
            ctx.state.text = " | ".join(ctx.state.outputs)

        @flow.step(name="finish")
        async def finish(ctx):
            return ctx.state.text or ""

        flow.spread(
            name="fan_out",
            branches={"fast": "branch_a", "deep": "run_child_in_branch"},
            join_to="fan_in",
        )
        flow.subflow(
            name="run_child_in_branch",
            child_flow=child,
        )
        flow.join(
            name="fan_in",
            branches=["fast", "deep"],
            reducer=reduce_results,
        )
        flow.add_edges([
            ("start", "prepare"),
            ("prepare", "fan_out"),
            ("fan_in", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow)
        assert result is not None

        workflow_runs = list((tmp_path / "subflow_in_spread_test").glob("run_*"))
        assert len(workflow_runs) == 1
        run_dir = workflow_runs[0]

        subflow_run_dir = run_dir / "subflows"
        assert subflow_run_dir.exists()

    asyncio.run(scenario())


# ------------------------------------------------------------------
# Feature 8: Validation hooks
# ------------------------------------------------------------------

def test_before_node_hook_fires_for_each_node(tmp_path):
    async def scenario():
        flow = LLMFlow(name="hook_before_node_test", state_type=DemoState, input_type=DemoInput, output_type=DemoResult)

        @flow.step()
        async def first(ctx):
            ctx.state.text = "first"

        @flow.step()
        async def finish(ctx):
            return DemoResult(text=ctx.state.text or "")

        flow.chain("start", "first", "finish", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        fired: list[str] = []

        @engine.before_node
        async def hook(ctx, node):
            fired.append(node.name)

        await engine.run(flow, input=DemoInput(text="hello"))
        assert "first" in fired
        assert "finish" in fired

    asyncio.run(scenario())


def test_after_node_hook_receives_result(tmp_path):
    async def scenario():
        flow = LLMFlow(name="hook_after_node_test", state_type=DemoState, input_type=DemoInput, output_type=DemoResult)

        @flow.step()
        async def first(ctx):
            ctx.state.text = "first"

        @flow.step()
        async def finish(ctx):
            return DemoResult(text=ctx.state.text or "")

        flow.chain("start", "first", "finish", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        results: dict[str, object] = {}

        @engine.after_node
        async def hook(ctx, node, result):
            results[node.name] = result

        await engine.run(flow, input=DemoInput(text="hello"))
        assert results["first"] is None
        assert isinstance(results["finish"], DemoResult)
        assert results["finish"].text == "first"

    asyncio.run(scenario())


def test_before_step_hook_fires_for_step_nodes(tmp_path):
    async def scenario():
        flow = LLMFlow(name="hook_before_step_test", state_type=DemoState)

        @flow.step()
        async def only_step(ctx):
            pass

        flow.chain("start", "only_step", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        fired: list[str] = []

        @engine.before_step
        async def hook(ctx, node):
            fired.append(node.name)

        await engine.run(flow)
        assert fired == ["only_step"]

    asyncio.run(scenario())


def test_after_step_hook_receives_result_and_error(tmp_path):
    async def scenario():
        flow = LLMFlow(name="hook_after_step_test", state_type=DemoState)

        @flow.step(name="good")
        async def good(ctx):
            return "ok"

        flow.chain("start", "good", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        results: list[tuple[object, object]] = []

        @engine.after_step
        async def hook(ctx, node, result, error):
            results.append((result, error))

        await engine.run(flow)
        assert len(results) == 1
        assert results[0][0] == "ok"
        assert results[0][1] is None

    asyncio.run(scenario())


def test_after_step_hook_fires_with_error_on_failure(tmp_path):
    async def scenario():
        flow = LLMFlow(name="hook_after_step_error_test", state_type=DemoState)

        @flow.step(name="fails")
        async def fails(ctx):
            raise ValueError("boom")

        flow.chain("start", "fails", "end")

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        captured: list[object] = []

        @engine.after_step
        async def hook(ctx, node, result, error):
            captured.append(error)

        with pytest.raises(ValueError):
            await engine.run(flow)
        assert len(captured) == 1
        assert isinstance(captured[0], ValueError)
        assert str(captured[0]) == "boom"

    asyncio.run(scenario())


def test_hooks_fire_in_spread_branches(tmp_path):
    async def scenario():
        @dataclass
        class BranchState:
            text: str | None = None
            outputs: list[str] | None = None

        flow = LLMFlow(name="hook_spread_test", state_type=BranchState)

        @flow.step(name="prepare")
        async def prepare(ctx):
            ctx.state.text = "seed"

        @flow.step(name="branch_a")
        async def branch_a(ctx):
            ctx.state.text = f"a:{ctx.state.text}"

        @flow.step(name="branch_b")
        async def branch_b(ctx):
            ctx.state.text = f"b:{ctx.state.text}"

        def reduce_results(ctx, branch_results):
            ctx.state.outputs = [b["state"].text for b in branch_results]
            ctx.state.text = " | ".join(ctx.state.outputs)

        @flow.step(name="finish")
        async def finish(ctx):
            pass

        flow.spread(
            name="fan_out",
            branches={"a": "branch_a", "b": "branch_b"},
            join_to="fan_in",
        )
        flow.join(
            name="fan_in",
            branches=["a", "b"],
            reducer=reduce_results,
        )
        flow.add_edges([
            ("start", "prepare"),
            ("prepare", "fan_out"),
            ("fan_in", "finish"),
            ("finish", "end"),
        ])

        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        fired_before: list[str] = []

        @engine.before_node
        async def hook(ctx, node):
            fired_before.append(node.name)

        await engine.run(flow)
        assert "branch_a" in fired_before
        assert "branch_b" in fired_before

    asyncio.run(scenario())


def test_runtime_event_create():
    from graphet.runtime.events import RuntimeEvent

    event = RuntimeEvent.create(seq=1, event_type="node.started", run_id="run-1", payload={"key": "val"}, node="step_a")
    assert event.seq == 1
    assert event.type == "node.started"
    assert event.run_id == "run-1"
    assert event.payload == {"key": "val"}
    assert event.node == "step_a"
    assert "T" in event.ts


def test_runtime_event_create_no_node():
    from graphet.runtime.events import RuntimeEvent

    event = RuntimeEvent.create(seq=0, event_type="workflow.started", run_id="run-1", payload={})
    assert event.node is None
    assert isinstance(event.ts, str)
