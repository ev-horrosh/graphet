"""Filesystem-backed persistence for workflow runs and artifacts."""

from __future__ import annotations


from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from graphet.persistence.base import RunHandle
from graphet.persistence.jsonl import append_jsonl, write_json
from graphet.runtime.events import RuntimeEvent


@dataclass
class RunContext(RunHandle):
    """Resolved filesystem paths and counters for a single workflow run."""

    workflow_name: str
    run_id: str
    run_dir: Path
    workflow_path: Path
    input_path: Path
    state_path: Path
    output_path: Path
    events_path: Path
    snapshots_path: Path
    artifacts_dir: Path
    branches_dir: Path
    human_gates_dir: Path
    checkpoint_path: Path
    seq: int = 0


class FilePersistence:
    """Persist workflow state, events, and artifacts under a run directory."""

    def __init__(self, base_dir: str | Path = "runs") -> None:
        """Create a persistence backend rooted at ``base_dir``."""

        self.base_dir = Path(base_dir)

    async def start_run(self, workflow_name: str, spec: object, input_data: object) -> RunContext:
        """Create a new run directory and seed its core artifact files."""

        now = datetime.now(timezone.utc)
        run_id = self._new_run_id(workflow_name, now)
        run_dir = self.base_dir / workflow_name / run_id
        artifacts_dir = run_dir / "artifacts"
        branches_dir = run_dir / "branches"
        human_gates_dir = run_dir / "human_gates"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        branches_dir.mkdir(parents=True, exist_ok=True)
        human_gates_dir.mkdir(parents=True, exist_ok=True)

        run = RunContext(
            workflow_name=workflow_name,
            run_id=run_id,
            run_dir=run_dir,
            workflow_path=run_dir / "workflow.json",
            input_path=run_dir / "input.json",
            state_path=run_dir / "state.json",
            output_path=run_dir / "output.json",
            events_path=run_dir / "events.jsonl",
            snapshots_path=run_dir / "state_snapshots.jsonl",
            artifacts_dir=artifacts_dir,
            branches_dir=branches_dir,
            human_gates_dir=human_gates_dir,
            checkpoint_path=run_dir / "checkpoint.json",
        )
        write_json(run.workflow_path, spec)
        write_json(run.input_path, input_data)
        run.events_path.touch()
        run.snapshots_path.touch()
        return run

    def _new_run_id(self, workflow_name: str, now: datetime) -> str:
        """Generate a unique run identifier for a workflow name."""

        base_run_id = now.strftime("run_%Y%m%d_%H%M%S")
        workflow_dir = self.base_dir / workflow_name
        run_id = base_run_id
        run_dir = workflow_dir / run_id
        if not run_dir.exists():
            return run_id
        while True:
            run_id = f"{base_run_id}_{uuid4().hex[:8]}"
            run_dir = workflow_dir / run_id
            if not run_dir.exists():
                return run_id

    async def load_run(self, run_dir: str | Path) -> RunContext:
        """Load an existing run context from disk."""

        run_path = Path(run_dir)
        events_path = run_path / "events.jsonl"
        seq = 0
        if events_path.exists():
            with events_path.open("r", encoding="utf-8") as handle:
                seq = sum(1 for _ in handle)
        return RunContext(
            workflow_name=run_path.parent.name,
            run_id=run_path.name,
            run_dir=run_path,
            workflow_path=run_path / "workflow.json",
            input_path=run_path / "input.json",
            state_path=run_path / "state.json",
            output_path=run_path / "output.json",
            events_path=events_path,
            snapshots_path=run_path / "state_snapshots.jsonl",
            artifacts_dir=run_path / "artifacts",
            branches_dir=run_path / "branches",
            human_gates_dir=run_path / "human_gates",
            checkpoint_path=run_path / "checkpoint.json",
            seq=seq,
        )

    async def load_run_by_id(self, workflow_name: str, run_id: str) -> RunContext:
        """Load a run context by workflow name and run ID."""
        return await self.load_run(self.base_dir / workflow_name / run_id)

    async def read_input(self, run: RunContext) -> object:
        """Read the persisted input payload for a run."""
        return json.loads(run.input_path.read_text())

    async def read_state(self, run: RunContext) -> object:
        """Read the persisted state payload for a run."""
        return json.loads(run.state_path.read_text())

    async def read_human_gate_artifact(self, run: RunContext, node_name: str) -> dict:
        """Read the human-gate artifact for a specific node."""
        path = run.human_gates_dir / node_name / "gate.json"
        return json.loads(path.read_text())  # type: ignore[return-value]

    async def write_event(self, run: RunContext, event_type: str, payload: dict, node: str | None = None) -> None:
        """Append a runtime event to the run's event log."""

        run.seq += 1
        event = RuntimeEvent.create(
            seq=run.seq,
            event_type=event_type,
            run_id=run.run_id,
            node=node,
            payload=payload,
        )
        append_jsonl(run.events_path, event)

    async def save_state(self, run: RunContext, state: object, node: str | None = None) -> None:
        """Persist the latest workflow state and append a snapshot entry."""

        write_json(run.state_path, state)
        run.seq += 1
        append_jsonl(run.snapshots_path, {"seq": run.seq, "node": node, "state": state})

    async def save_output(self, run: RunContext, output: object) -> None:
        """Persist the final workflow output."""

        write_json(run.output_path, output)

    async def save_artifact(self, run: RunContext, artifact_type: str, content: object | bytes) -> str:
        """Persist a named artifact and return its path."""

        suffix = ".bin" if isinstance(content, bytes) else ".json"
        artifact_path = run.artifacts_dir / f"{artifact_type}{suffix}"
        if isinstance(content, bytes):
            artifact_path.write_bytes(content)
        else:
            write_json(artifact_path, content)
        return str(artifact_path)

    async def save_checkpoint(self, run: RunContext, node: str | None = None, pre_execution: bool = False) -> None:
        """Persist a checkpoint marking the last completed node."""

        write_json(run.checkpoint_path, {
            "last_node": node,
            "status": "pre_execution" if pre_execution else "running",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    async def load_checkpoint(self, run: RunContext) -> dict | None:
        """Read the checkpoint file, returning None if it doesn't exist."""

        if not run.checkpoint_path.exists():
            return None
        return json.loads(run.checkpoint_path.read_text())

    async def mark_completed(self, run: RunContext) -> None:
        """Set checkpoint status to 'completed' for a finished workflow."""

        write_json(run.checkpoint_path, {
            "last_node": None,
            "status": "completed",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    async def save_branch_artifacts(
        self,
        run: RunContext,
        branch_name: str,
        *,
        join_to: str,
        start: str,
        state: object,
        output: object,
    ) -> None:
        """Persist per-branch state and output produced by a spread node."""

        branch_dir = run.branches_dir / branch_name
        branch_dir.mkdir(parents=True, exist_ok=True)
        write_json(branch_dir / "branch.json", {"branch": branch_name, "join_to": join_to, "start": start})
        write_json(branch_dir / "state.json", state)
        write_json(branch_dir / "output.json", output)

    async def save_human_gate_artifact(
        self,
        run: RunContext,
        node_name: str,
        *,
        approve_to: str,
        reject_to: str | None,
        state: object,
        status: str = "waiting",
        decision: str | None = None,
    ) -> None:
        """Persist the review artifact for a human-gate node."""

        gate_dir = run.human_gates_dir / node_name
        gate_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "node": node_name,
            "status": status,
            "approve_to": approve_to,
            "reject_to": reject_to,
            "state": state,
        }
        if decision is not None:
            payload["decision"] = decision
        write_json(gate_dir / "gate.json", payload)
