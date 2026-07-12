"""Integration-style flows without importing examples/ or calling real LLMs.

Uses deterministic async steps as stand-ins for extract/classify/draft.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

from graphet import LLMFlow, WorkflowEngine
from graphet.persistence import FilePersistence


@dataclass
class EmailInput:
    email_id: str
    body: str


@dataclass
class EmailState:
    intent: str = ""
    route_key: str = ""
    draft_reply: str = ""
    final_reply: str = ""
    review_status: str | None = None


@dataclass
class EmailResult:
    route_key: str
    final_reply: str


def _build_support_flow() -> LLMFlow:
    """Small support-shaped graph: classify → route → draft → optional human gate → finish."""

    flow = LLMFlow(
        name="support_email_fixture",
        state_type=EmailState,
        input_type=EmailInput,
        output_type=EmailResult,
    )

    @flow.step()
    async def classify(ctx):
        body = ctx.inputs.body.lower()
        if "hours" in body or "open" in body:
            ctx.state.intent = "hours"
            ctx.state.route_key = "answer_hours"
        elif "urgent" in body or "down" in body or "escalate" in body:
            ctx.state.intent = "escalation"
            ctx.state.route_key = "escalate_issue"
        else:
            ctx.state.intent = "other"
            ctx.state.route_key = "answer_hours"

    @flow.step()
    async def answer_hours(ctx):
        ctx.state.draft_reply = "Our hours are Mon-Fri 8:00-5:00."
        ctx.state.final_reply = ctx.state.draft_reply

    @flow.step()
    async def escalate_issue(ctx):
        ctx.state.draft_reply = "Escalating to the on-call manager."
        ctx.state.final_reply = ctx.state.draft_reply
        ctx.state.review_status = "waiting"

    @flow.step()
    async def finish(ctx):
        return EmailResult(route_key=ctx.state.route_key, final_reply=ctx.state.final_reply or "")

    flow.route(
        name="route_by_intent",
        selector="state.route_key",
        routes={
            "answer_hours": "answer_hours",
            "escalate_issue": "escalate_issue",
        },
        fallback="answer_hours",
    )
    flow.human_gate(name="human_review", approve_to="finish", reject_to="finish")
    flow.chain("start", "classify", "route_by_intent")
    flow.add_edges([
        ("answer_hours", "finish"),
        ("escalate_issue", "human_review"),
        ("finish", "end"),
    ])
    return flow


def test_hours_email_runs_to_completion(tmp_path):
    async def scenario():
        flow = _build_support_flow()
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path / "runs"))
        result = await engine.run(
            flow,
            input=EmailInput(email_id="hours-1", body="What time are you open tomorrow?"),
        )
        assert result is not None
        assert result.route_key == "answer_hours"
        assert "hours" in result.final_reply.lower()

    asyncio.run(scenario())


def test_escalation_email_pauses_and_resumes(tmp_path):
    async def scenario():
        base_dir = tmp_path / "runs"
        flow = _build_support_flow()
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=base_dir))
        first = await engine.run(
            flow,
            input=EmailInput(
                email_id="esc-1",
                body="Our line is down. Call me now and escalate this issue.",
            ),
        )
        assert first is None

        run_dirs = sorted((base_dir / flow.name).glob("run_*"))
        assert run_dirs
        run_dir = run_dirs[-1]
        gate_path = run_dir / "human_gates" / "human_review" / "gate.json"
        assert gate_path.exists()

        edited_state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        edited_state["review_status"] = "approved"
        edited_state["final_reply"] = f"APPROVED: {edited_state['draft_reply']}"

        final = await engine.resume_human_gate(
            flow,
            run_dir.name,
            node_name="human_review",
            decision="approve",
            edited_state=edited_state,
        )
        assert final is not None
        assert final.route_key == "escalate_issue"
        assert "APPROVED:" in final.final_reply

    asyncio.run(scenario())
