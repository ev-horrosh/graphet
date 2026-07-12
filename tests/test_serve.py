"""Tests for the graphet droplet HTTP server."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="requires fastapi and uvicorn (pip install graphet[serve])")

from fastapi.testclient import TestClient  # noqa: E402

from graphet.register import clear_default_registries  # noqa: E402
from graphet.serve import create_app  # noqa: E402


def _unique() -> str:
    return uuid.uuid4().hex[:12]


def _write_yaml(flows_dir: Path, name: str) -> None:
    yaml = f"""\
name: {name}
state_model: State
input_model: Input
output_model: Output
nodes:
  echo:
    type: step
    function: echo
  finish:
    type: step
    function: finish
edges:
  - from: start
    to: echo
  - from: echo
    to: finish
  - from: finish
    to: end
"""
    (flows_dir / f"{name}.yaml").write_text(yaml)


def _write_agent(agents_dir: Path) -> None:
    py = '''\
from graphet.register import register, register_model
from dataclasses import dataclass

@register_model
@dataclass
class Input:
    text: str

@register_model
@dataclass
class State:
    text: str = ""

@register_model
@dataclass
class Output:
    result: str

@register
async def echo(ctx):
    ctx.state.text = ctx.inputs.text

@register
async def finish(ctx):
    return Output(result=ctx.state.text)
'''
    (agents_dir / "agent.py").write_text(py)


def test_health(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_workflows_empty(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.get("/workflows")
    assert resp.status_code == 200
    assert resp.json() == {"workflows": []}


def test_workflows_list(tmp_path: Path) -> None:
    flows_dir = tmp_path / "flows"
    flows_dir.mkdir(parents=True)
    _write_yaml(flows_dir, "wf_a")

    app = create_app(flows_dir=flows_dir, agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.get("/workflows")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["workflows"]) == 1
    assert data["workflows"][0]["name"] == "wf_a"
    assert data["workflows"][0]["nodes"] == 2


def test_run_not_found(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.post("/run/missing", json={"input": {}})
    assert resp.status_code == 404


def test_webhook_not_found(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.post("/webhook/missing", json={})
    assert resp.status_code == 404


def test_resume_not_found(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.post("/resume/missing/run_123", json={})
    assert resp.status_code == 404


def test_gate_missing_node(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.post("/gate/wf/run_123", json={})
    assert resp.status_code == 400
    assert "node" in resp.json()["detail"].lower()


def test_gate_missing_decision(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.post("/gate/wf/run_123", json={"node": "review"})
    assert resp.status_code == 400
    assert "decision" in resp.json()["detail"].lower()


def test_gate_not_found(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.post("/gate/missing/run_123", json={"node": "review", "decision": "approve"})
    assert resp.status_code == 404


def test_runs_empty(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.get("/runs/myflow")
    assert resp.status_code == 200
    assert resp.json() == {"workflow": "myflow", "runs": []}


def test_runs_list(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    flow_dir = runs_dir / "myflow"
    flow_dir.mkdir(parents=True)

    for run_name, status in [("run_a", "completed"), ("run_b", "running")]:
        run_dir = flow_dir / run_name
        run_dir.mkdir()
        (run_dir / "checkpoint.json").write_text(
            json.dumps({"last_node": None, "status": status})
        )

    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=runs_dir)
    client = TestClient(app)
    resp = client.get("/runs/myflow")
    assert resp.status_code == 200
    data = resp.json()
    assert data["workflow"] == "myflow"
    assert len(data["runs"]) == 2
    statuses = {r["run_id"]: r["status"] for r in data["runs"]}
    assert statuses["run_a"] == "completed"
    assert statuses["run_b"] == "running"


def test_events_not_found(tmp_path: Path) -> None:
    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=tmp_path / "runs")
    client = TestClient(app)
    resp = client.get("/runs/myflow/nonexistent/events")
    assert resp.status_code == 404


def test_events_empty(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "wf" / "run_1"
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_text("")

    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=runs_dir)
    client = TestClient(app)
    resp = client.get("/runs/wf/run_1/events")
    assert resp.status_code == 200
    assert resp.json() == {"run_id": "run_1", "workflow": "wf", "events": []}


def test_events_list(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "wf" / "run_1"
    run_dir.mkdir(parents=True)
    events_path = run_dir / "events.jsonl"
    events_path.write_text(
        '{"seq":1,"event":"node.started","node":"echo"}\n'
        '{"seq":2,"event":"node.finished","node":"echo"}\n'
    )

    app = create_app(flows_dir=tmp_path / "flows", agents_dir=tmp_path / "agents", runs_dir=runs_dir)
    client = TestClient(app)
    resp = client.get("/runs/wf/run_1/events")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "run_1"
    assert len(data["events"]) == 2
    assert data["events"][0]["seq"] == 2  # newest first


def test_run_executes_workflow(tmp_path: Path) -> None:
    wf_name = f"serve_test_{_unique()}"
    flows_dir = tmp_path / "flows"
    agents_dir = tmp_path / "agents"
    runs_dir = tmp_path / "runs"
    flows_dir.mkdir(parents=True)
    agents_dir.mkdir(parents=True)

    _write_yaml(flows_dir, wf_name)
    _write_agent(agents_dir)

    clear_default_registries()

    app = create_app(flows_dir=flows_dir, agents_dir=agents_dir, runs_dir=runs_dir)
    client = TestClient(app)

    resp = client.post(f"/run/{wf_name}", json={"input": {"text": "hello"}})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["output"]["result"] == "hello"
    assert data["run_id"] != "?"


def test_run_with_webhook_syntax(tmp_path: Path) -> None:
    wf_name = f"serve_wh_{_unique()}"
    flows_dir = tmp_path / "flows"
    agents_dir = tmp_path / "agents"
    runs_dir = tmp_path / "runs"
    flows_dir.mkdir(parents=True)
    agents_dir.mkdir(parents=True)

    _write_yaml(flows_dir, wf_name)
    _write_agent(agents_dir)

    clear_default_registries()

    app = create_app(flows_dir=flows_dir, agents_dir=agents_dir, runs_dir=runs_dir)
    client = TestClient(app)

    resp = client.post(f"/webhook/{wf_name}", json={"text": "world"})
    assert resp.status_code == 202
    data = resp.json()
    assert data["status"] == "accepted"
    assert "run_id" in data
