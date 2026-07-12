"""CLI for operating graphet workflows on a droplet.

Three commands — ``run``, ``status``, ``gate`` — cover the daily ops needs
of an operator SSH'd into a droplet: trigger work, check what's happening,
and unblock human-review gates.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import click

from graphet import WorkflowCompiler, WorkflowEngine, load_workflow_spec
from graphet.persistence import FilePersistence

def _import_agents(agents_dir: Path) -> None:
    """Import all non-hidden Python modules in *agents_dir*.

    This triggers ``@register`` / ``@register_model`` decorators, populating
    the default function and state registries so the ``WorkflowCompiler`` can
    resolve names declared in the YAML spec.
    """
    if not agents_dir.is_dir():
        return
    for py_file in sorted(agents_dir.iterdir()):
        if py_file.suffix != ".py" or py_file.name.startswith("_"):
            continue
        module_name = py_file.stem
        spec = importlib.util.spec_from_file_location(module_name, py_file)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


def _load_flow(workflow_name: str, flows_dir: Path, agents_dir: Path) -> object:
    """Load and compile a YAML workflow spec.

    Steps:
        1. Import agent modules to seed the default registries.
        2. Find and load the ``.yaml`` / ``.yml`` spec file.
        3. Compile into an executable ``LLMFlow``.

    Returns:
        The compiled flow object.
    """
    _import_agents(agents_dir)

    yaml_path = flows_dir / f"{workflow_name}.yaml"
    if not yaml_path.exists():
        yaml_path = flows_dir / f"{workflow_name}.yml"
    if not yaml_path.exists():
        raise click.UsageError(
            f"Workflow {workflow_name!r} not found in {flows_dir} "
            f"(looked for .yaml and .yml)"
        )

    spec = load_workflow_spec(yaml_path)
    return WorkflowCompiler().compile(spec)


def _hydrate(obj: object, model_type: type | None) -> object:
    """Convert a JSON-compatible dict into a typed model instance, if possible.

    Supports both Pydantic ``model_validate`` and dataclass reconstruction.
    """
    if obj is None or model_type is None:
        return obj
    if isinstance(obj, model_type):
        return obj
    if not isinstance(obj, dict):
        return obj

    pydantic_validate = getattr(model_type, "model_validate", None)
    if pydantic_validate is not None:
        return pydantic_validate(obj)

    if hasattr(model_type, "__dataclass_fields__"):
        from dataclasses import fields

        field_names = {f.name for f in fields(model_type)}
        return model_type(**{k: v for k, v in obj.items() if k in field_names})

    return obj


def _serialize(obj: object) -> object:
    """Convert a model instance to a JSON-compatible dict."""
    if obj is None:
        return None
    pydantic = getattr(obj, "model_dump", None)
    if pydantic:
        return pydantic()
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(obj)
    return obj


def _find_latest_incomplete_run(runs_dir: Path, flow_name: str) -> str | None:
    """Return the run_id of the most recent incomplete run, or ``None``."""
    flow_run_dir = runs_dir / flow_name
    if not flow_run_dir.is_dir():
        return None

    run_dirs = sorted(
        (d for d in flow_run_dir.iterdir() if d.is_dir()),
        reverse=True,
    )
    for run_dir in run_dirs:
        ckpt_path = run_dir / "checkpoint.json"
        if not ckpt_path.exists():
            continue
        try:
            ckpt = json.loads(ckpt_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if ckpt.get("status") != "completed":
            return run_dir.name
    return None


def _human_age(path: Path) -> str:
    """Return a human-readable age string for a file or directory."""
    try:
        if path.is_dir():
            mtime = datetime.fromtimestamp(path.stat().st_ctime, tz=timezone.utc)
        else:
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return "?"
    delta = datetime.now(timezone.utc) - mtime
    if delta.total_seconds() < 60:
        return f"{int(delta.total_seconds())}s"
    if delta.total_seconds() < 3600:
        return f"{int(delta.total_seconds() // 60)}m"
    return f"{int(delta.total_seconds() // 3600)}h"


def _status_string(ckpt: dict | None) -> str:
    """Derive a short human-readable status from a checkpoint dict."""
    if ckpt is None:
        return "no_checkpoint"
    status = ckpt.get("status", "unknown")
    if status == "completed":
        return "completed"
    if status == "waiting":
        return "gate:waiting"
    if status == "pre_execution":
        return "pre_exec"
    return "running"


def _node_string(ckpt: dict | None) -> str:
    """Return the last node name or a placeholder."""
    if ckpt is None:
        return "—"
    node = ckpt.get("last_node")
    return str(node) if node is not None else "—"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
def main() -> None:
    """Operate graphet workflows on a droplet.

    \b
    Commands:
      run     Start or resume a workflow.
      status  Show recent run history.
      gate    Approve or reject a human-review gate.
    """


@main.command()
@click.argument("workflow")
@click.option("--input", "input_str", metavar="JSON", default=None,
              help="Workflow input as a JSON string.")
@click.option("--input-file", "input_file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Workflow input from a JSON file.")
@click.option("--resume-if-exists", is_flag=True, default=False,
              help="Auto-resume the latest incomplete run instead of starting fresh.")
@click.option("--flows-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./flows"), show_default=True,
              help="Directory with workflow YAML files.")
@click.option("--agents-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./agents"), show_default=True,
              help="Directory with agent Python modules.")
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./runs"), show_default=True,
              help="Directory for run persistence.")
def run(
    workflow: str,
    input_str: str | None,
    input_file: Path | None,
    resume_if_exists: bool,
    flows_dir: Path,
    agents_dir: Path,
    runs_dir: Path,
) -> None:
    """Start or resume a workflow.

    If ``--resume-if-exists`` is set and an incomplete run is found, the
    workflow resumes from its last checkpoint. Otherwise a fresh run begins.
    """
    flow = _load_flow(workflow, flows_dir.resolve(), agents_dir.resolve())

    raw_input: object | None = None
    if input_file is not None:
        raw_input = json.loads(input_file.read_text())
    elif input_str is not None:
        raw_input = json.loads(input_str)
    input_data = _hydrate(raw_input, getattr(flow, "input_type", None))

    runs_dir_resolved = runs_dir.resolve()
    runs_dir_resolved.mkdir(parents=True, exist_ok=True)
    engine = WorkflowEngine(persistence=FilePersistence(base_dir=runs_dir_resolved))

    if resume_if_exists:
        run_id = _find_latest_incomplete_run(runs_dir_resolved, flow.name)
        if run_id is not None:
            click.echo(f"Resuming run {run_id}...", err=True)
            result = asyncio.run(engine.resume(flow, run_id))
            _print_result(result)
            return

    result = asyncio.run(engine.run(flow, input=input_data))
    _print_result(result)


def _print_result(result: object | None) -> None:
    """Print a workflow result to stdout."""
    if result is None:
        click.echo(
            json.dumps({"status": "paused", "hint": "Use 'graphet gate' to approve or reject the gate"})
        )
    else:
        click.echo(json.dumps(_serialize(result), indent=2, default=str))


@main.command()
@click.argument("workflow")
@click.option("--last", default=5, show_default=True,
              help="Number of recent runs to display.")
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./runs"), show_default=True,
              help="Directory for run persistence.")
def status(workflow: str, last: int, runs_dir: Path) -> None:
    """Show recent run history for a workflow."""
    flow_run_dir = runs_dir.resolve() / workflow
    if not flow_run_dir.is_dir():
        click.echo(f"No runs found for workflow {workflow!r} in {runs_dir}")
        return

    run_dirs = sorted(
        (d for d in flow_run_dir.iterdir() if d.is_dir()),
        key=lambda d: d.name,
        reverse=True,
    )[:last]

    if not run_dirs:
        click.echo(f"No runs found for workflow {workflow!r}")
        return

    rows: list[tuple[str, str, str, str]] = []
    for run_dir in run_dirs:
        run_id = run_dir.name
        ckpt_path = run_dir / "checkpoint.json"
        ckpt: dict | None = None
        if ckpt_path.exists():
            try:
                ckpt = json.loads(ckpt_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        st = _status_string(ckpt)
        last_node = _node_string(ckpt)
        age = _human_age(ckpt_path if ckpt_path.exists() else run_dir)
        rows.append((run_id, st, last_node, age))

    col_w = max(len(r[0]) for r in rows) + 2 if rows else 10
    click.echo(f"{'Run ID':<{col_w}} {'Status':<16} {'Node':<16} Age")
    click.echo("-" * (col_w + 50))
    for run_id, st, last_node, age in rows:
        click.echo(f"{run_id:<{col_w}} {st:<16} {last_node:<16} {age}")


@main.command()
@click.argument("workflow")
@click.argument("run_id")
@click.option("--node", required=True,
              help="Human gate node name to resume.")
@click.option("--approve", "decision", flag_value="approve",
              help="Approve the gate and continue.")
@click.option("--reject", "decision", flag_value="reject",
              help="Reject the gate and follow the reject path.")
@click.option("--edit", "edit_str", metavar="JSON", default=None,
              help="Edited state as a JSON string.")
@click.option("--edit-file", "edit_file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Edited state from a JSON file.")
@click.option("--flows-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./flows"), show_default=True,
              help="Directory with workflow YAML files.")
@click.option("--agents-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./agents"), show_default=True,
              help="Directory with agent Python modules.")
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("./runs"), show_default=True,
              help="Directory for run persistence.")
def gate(
    workflow: str,
    run_id: str,
    node: str,
    decision: str | None,
    edit_str: str | None,
    edit_file: Path | None,
    flows_dir: Path,
    agents_dir: Path,
    runs_dir: Path,
) -> None:
    """Approve or reject a human-review gate.

    Requires ``--node`` and exactly one of ``--approve`` / ``--reject``.
    Optionally pass ``--edit`` or ``--edit-file`` to modify state before
    the workflow continues.
    """
    if decision is None:
        raise click.UsageError("Specify either --approve or --reject")

    flow = _load_flow(workflow, flows_dir.resolve(), agents_dir.resolve())

    raw_edit: object | None = None
    if edit_file is not None:
        raw_edit = json.loads(edit_file.read_text())
    elif edit_str is not None:
        raw_edit = json.loads(edit_str)
    edited_state = _hydrate(raw_edit, getattr(flow, "state_type", None))
    if isinstance(edited_state, dict) and hasattr(getattr(flow, "state_type", None), "__dataclass_fields__"):
        edited_state = _hydrate(edited_state, flow.state_type)

    runs_dir_resolved = runs_dir.resolve()
    engine = WorkflowEngine(persistence=FilePersistence(base_dir=runs_dir_resolved))

    result = asyncio.run(
        engine.resume_human_gate(
            flow,
            run_id,
            node_name=node,
            decision=decision,
            edited_state=edited_state,
        )
    )
    _print_result(result)


if __name__ == "__main__":
    main()
