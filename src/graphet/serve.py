"""HTTP server for operating graphet workflows on a droplet."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from graphet.runtime.helpers import single_next

try:
    from fastapi import FastAPI, HTTPException
    import uvicorn
except ImportError as _exc:
    _fastapi_import_error = _exc
else:
    _fastapi_import_error = None


from graphet import WorkflowEngine, load_workflow_spec
from graphet.cli import _hydrate, _load_flow, _serialize, _human_age, _status_string, _node_string
from graphet.persistence import FilePersistence


class _FlowCache:
    """Cache compiled flows keyed by workflow name."""

    def __init__(self, flows_dir: Path, agents_dir: Path, runs_dir: Path) -> None:
        self.flows_dir = flows_dir
        self.agents_dir = agents_dir
        self.runs_dir = runs_dir
        self._cache: dict[str, Any] = {}

    def get_or_load(self, name: str) -> Any:
        if name not in self._cache:
            flow = _load_flow(name, self.flows_dir, self.agents_dir)
            self._cache[name] = flow
        return self._cache[name]


def _list_workflows(flows_dir: Path) -> list[dict[str, object]]:
    """List all workflow YAML files in a directory with basic metadata."""
    workflows: list[dict[str, object]] = []
    if not flows_dir.is_dir():
        return workflows
    for yaml_path in sorted(flows_dir.iterdir()):
        if yaml_path.suffix not in (".yaml", ".yml"):
            continue
        try:
            spec = load_workflow_spec(yaml_path)
        except Exception:
            continue
        workflows.append({
            "name": spec.name,
            "yaml": yaml_path.name,
            "nodes": len(spec.nodes),
        })
    return workflows


def _read_events_jsonl(events_path: Path) -> list[dict[str, object]]:
    """Read and reverse a JSONL events file, skipping malformed lines."""
    if not events_path.exists():
        return []
    lines = events_path.read_text().strip().split("\n")
    events: list[dict[str, object]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    events.reverse()
    return events


def create_app(
    flows_dir: str | Path = "flows",
    agents_dir: str | Path = "agents",
    runs_dir: str | Path = "runs",
) -> FastAPI:
    """Create a FastAPI application for running graphet workflows over HTTP.

    Args:
        flows_dir: Directory containing workflow YAML files.
        agents_dir: Directory containing agent Python modules.
        runs_dir: Directory for run persistence.

    Returns:
        A configured FastAPI application.
    """
    if _fastapi_import_error is not None:
        raise ImportError(
            "graphet[serve] dependencies not installed. Run: pip install 'graphet[serve]'"
        ) from _fastapi_import_error

    flows_path = Path(flows_dir).resolve()
    agents_path = Path(agents_dir).resolve()
    runs_path = Path(runs_dir).resolve()

    app = FastAPI(title="graphet-serve", version="0.1.0")

    def _get_cache() -> _FlowCache:
        if not hasattr(app.state, "_cache"):
            app.state._cache = _FlowCache(flows_path, agents_path, runs_path)
        return app.state._cache

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Return a simple health-check response."""
        return {"status": "ok"}

    @app.get("/workflows")
    async def workflows() -> dict[str, list[dict[str, object]]]:
        """List all discoverable workflows."""
        return {"workflows": _list_workflows(flows_path)}

    @app.post("/run/{workflow}")
    async def run(workflow: str, body: dict) -> dict[str, object]:
        """Execute a workflow synchronously and return the result."""
        cache = _get_cache()
        try:
            flow = cache.get_or_load(workflow)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Workflow {workflow!r} not found: {exc}")

        input_data = _hydrate(body.get("input"), getattr(flow, "input_type", None))
        runs_path.mkdir(parents=True, exist_ok=True)
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=runs_path))

        try:
            result = await engine.run(flow, input=input_data)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        run_id = getattr(engine._last_run, "run_id", "?") if engine._last_run else "?"
        if result is None:
            return {
                "run_id": run_id,
                "output": None,
                "status": "gate:waiting",
                "hint": f"Use POST /gate/{workflow}/{run_id} to approve or reject",
            }
        return {"run_id": run_id, "output": _serialize(result), "status": "completed"}

    @app.post("/webhook/{workflow}", status_code=202)
    async def webhook(workflow: str, body: dict[str, object]) -> dict[str, object]:
        """Accept a workflow request and execute it in the background."""
        cache = _get_cache()
        try:
            flow = cache.get_or_load(workflow)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Workflow {workflow!r} not found: {exc}")

        input_data = _hydrate(body, getattr(flow, "input_type", None))
        runs_path.mkdir(parents=True, exist_ok=True)
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=runs_path))

        run = await engine.persistence.start_run(
            workflow_name=flow.name,
            spec=flow.describe(),
            input_data=input_data,
        )
        asyncio.ensure_future(_run_background(flow, engine, run, input_data))
        return {"run_id": run.run_id, "status": "accepted"}

    @app.post("/resume/{workflow}/{run_id}")
    async def resume(workflow: str, run_id: str) -> dict[str, object]:
        """Resume a previously gated workflow run."""
        cache = _get_cache()
        try:
            flow = cache.get_or_load(workflow)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Workflow {workflow!r} not found: {exc}")

        runs_path.mkdir(parents=True, exist_ok=True)
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=runs_path))

        try:
            result = await engine.resume(flow, run_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if result is None:
            return {"run_id": run_id, "output": None, "status": "gate:waiting"}
        return {"run_id": run_id, "output": _serialize(result), "status": "completed"}

    @app.post("/gate/{workflow}/{run_id}")
    async def gate(workflow: str, run_id: str, body: dict[str, object]) -> dict[str, object]:
        """Approve, reject, or edit state at a human gate."""
        node_name = body.get("node")
        if not node_name:
            raise HTTPException(status_code=400, detail="Missing 'node' in request body")
        decision = body.get("decision")
        if not decision:
            raise HTTPException(status_code=400, detail="Missing 'decision' in request body")
        edited_state = body.get("edited_state")

        cache = _get_cache()
        try:
            flow = cache.get_or_load(workflow)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Workflow {workflow!r} not found: {exc}")

        edited = _hydrate(edited_state, getattr(flow, "state_type", None))

        runs_path.mkdir(parents=True, exist_ok=True)
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=runs_path))

        try:
            result = await engine.resume_human_gate(
                flow,
                run_id,
                node_name=node_name,
                decision=decision,
                edited_state=edited,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if result is None:
            return {"run_id": run_id, "output": None, "status": "gate:waiting"}
        return {"run_id": run_id, "output": _serialize(result), "status": "completed"}

    @app.get("/runs/{workflow}")
    async def runs(workflow: str) -> dict[str, object]:
        """List all runs for a workflow, newest first."""
        flow_run_dir = runs_path / workflow
        if not flow_run_dir.is_dir():
            return {"workflow": workflow, "runs": []}

        run_dirs = sorted(
            (d for d in flow_run_dir.iterdir() if d.is_dir()),
            key=lambda d: d.name,
            reverse=True,
        )

        result_runs: list[dict[str, object]] = []
        for run_dir in run_dirs:
            ckpt_path = run_dir / "checkpoint.json"
            ckpt: dict | None = None
            if ckpt_path.exists():
                try:
                    ckpt = json.loads(ckpt_path.read_text())
                except (json.JSONDecodeError, OSError):
                    pass
            entry: dict[str, object] = {
                "run_id": run_dir.name,
                "status": _status_string(ckpt),
                "age": _human_age(ckpt_path if ckpt_path.exists() else run_dir),
            }
            last_node = _node_string(ckpt)
            if last_node != "—":
                entry["last_node"] = last_node
            result_runs.append(entry)

        return {"workflow": workflow, "runs": result_runs}

    @app.get("/runs/{workflow}/{run_id}/events")
    async def run_events(workflow: str, run_id: str) -> dict[str, object]:
        """Return all events for a specific run, newest first."""
        events_path = runs_path / workflow / run_id / "events.jsonl"
        if not events_path.exists():
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        events = _read_events_jsonl(events_path)
        return {"run_id": run_id, "workflow": workflow, "events": events}

    return app


async def _run_background(flow: Any, engine: WorkflowEngine, run: Any, input_data: object) -> None:
    """Execute a workflow in the background (used by webhook endpoint)."""
    try:
        state = flow.state_type() if isinstance(flow.state_type, type) else None
        await engine.persistence.write_event(
            run, event_type="workflow.started", payload={"workflow": flow.name}
        )
        await engine.persistence.save_state(run, state)
        await engine._execute_session(
            flow=flow,
            run=run,
            state=state,
            input=input_data,
            deps=None,
            start_node=single_next(flow, "start"),
        )
    except Exception:
        pass  # background task failure is logged via engine events


def main() -> None:
    """Entry point for ``graphet-serve`` CLI command."""
    if _fastapi_import_error is not None:
        raise ImportError(
            "graphet[serve] dependencies not installed. Run: pip install 'graphet[serve]'"
        ) from _fastapi_import_error

    import argparse

    parser = argparse.ArgumentParser(description="graphet droplet server")
    parser.add_argument("--flows", default="flows", help="Workflow YAML directory")
    parser.add_argument("--agents", default="agents", help="Agent Python modules directory")
    parser.add_argument("--runs", default="runs", help="Run persistence directory")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    args = parser.parse_args()

    app = create_app(flows_dir=args.flows, agents_dir=args.agents, runs_dir=args.runs)
    uvicorn.run(app, host=args.host, port=args.port)
