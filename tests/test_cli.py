"""Tests for the graphet droplet CLI."""

import json
from pathlib import Path

from click.testing import CliRunner

from graphet.cli import (
    _find_latest_incomplete_run,
    _human_age,
    _node_string,
    _status_string,
    main,
)


def test_cli_help() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "status" in result.output
    assert "gate" in result.output


def test_run_help() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "--resume-if-exists" in result.output
    assert "--input" in result.output
    assert "--flows-dir" in result.output


def test_status_help() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["status", "--help"])
    assert result.exit_code == 0
    assert "--last" in result.output


def test_gate_help() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["gate", "--help"])
    assert result.exit_code == 0
    assert "--approve" in result.output
    assert "--reject" in result.output
    assert "--node" in result.output


def test_status_no_runs(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, [
        "status", "nonexistent", "--runs-dir", str(tmp_path / "runs"),
    ])
    assert result.exit_code == 0
    assert "No runs found" in result.output


def test_status_shows_table(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    flow_dir = runs_dir / "my_workflow"
    flow_dir.mkdir(parents=True)

    for run_name, status, last_node in [
        ("run_a", "completed", None),
        ("run_b", "running", "step_2"),
    ]:
        run_dir = flow_dir / run_name
        run_dir.mkdir()
        ckpt = {"last_node": last_node, "status": status}
        (run_dir / "checkpoint.json").write_text(json.dumps(ckpt))

    runner = CliRunner()
    result = runner.invoke(main, [
        "status", "my_workflow", "--runs-dir", str(runs_dir),
    ])
    assert result.exit_code == 0
    assert "run_b" in result.output
    assert "run_a" in result.output
    assert "step_2" in result.output
    assert "completed" in result.output
    assert "running" in result.output


def test_status_limits_to_last_flag(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    flow_dir = runs_dir / "demo"
    flow_dir.mkdir(parents=True)

    for i in range(10):
        run_dir = flow_dir / f"run_{i:04d}"
        run_dir.mkdir()
        (run_dir / "checkpoint.json").write_text(
            json.dumps({"last_node": None, "status": "completed"})
        )

    runner = CliRunner()
    result = runner.invoke(main, [
        "status", "demo", "--last", "3", "--runs-dir", str(runs_dir),
    ])
    assert result.exit_code == 0
    lines = [l for l in result.output.splitlines() if l.strip() and not l.startswith("-") and not l.startswith("Run ID")]
    assert len(lines) == 3


def test_find_latest_incomplete_run(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    flow_dir = runs_dir / "wf"
    flow_dir.mkdir(parents=True)

    (flow_dir / "run_completed").mkdir()
    (flow_dir / "run_completed" / "checkpoint.json").write_text(
        json.dumps({"status": "completed"})
    )
    (flow_dir / "run_incomplete").mkdir()
    (flow_dir / "run_incomplete" / "checkpoint.json").write_text(
        json.dumps({"status": "running", "last_node": "step_x"})
    )

    result = _find_latest_incomplete_run(runs_dir, "wf")
    assert result == "run_incomplete"


def test_find_latest_incomplete_run_no_runs(tmp_path: Path) -> None:
    assert _find_latest_incomplete_run(tmp_path / "runs", "wf") is None


def test_find_latest_incomplete_run_all_completed(tmp_path: Path) -> None:
    flow_dir = tmp_path / "runs" / "wf"
    flow_dir.mkdir(parents=True)
    (flow_dir / "run_1").mkdir()
    (flow_dir / "run_1" / "checkpoint.json").write_text(
        json.dumps({"status": "completed"})
    )
    assert _find_latest_incomplete_run(tmp_path / "runs", "wf") is None


def test_status_string() -> None:
    assert _status_string(None) == "no_checkpoint"
    assert _status_string({"status": "completed"}) == "completed"
    assert _status_string({"status": "waiting"}) == "gate:waiting"
    assert _status_string({"status": "pre_execution"}) == "pre_exec"
    assert _status_string({"status": "running"}) == "running"
    assert _status_string({"status": "unknown"}) == "running"
    assert _status_string({}) == "running"


def test_node_string() -> None:
    assert _node_string(None) == "—"
    assert _node_string({"last_node": "step_a"}) == "step_a"
    assert _node_string({"last_node": None}) == "—"
    assert _node_string({"last_node": "end"}) == "end"


def test_human_age(tmp_path: Path) -> None:
    f = tmp_path / "test.txt"
    f.write_text("hello")
    age = _human_age(f)
    assert age.endswith("s")


def test_run_missing_workflow_yaml(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, [
        "run", "nonexistent",
        "--flows-dir", str(tmp_path / "flows"),
        "--agents-dir", str(tmp_path / "agents"),
        "--runs-dir", str(tmp_path / "runs"),
    ])
    assert result.exit_code != 0
    assert "not found" in result.output


def test_gate_requires_approve_or_reject(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, [
        "gate", "wf", "run_1",
        "--node", "review",
        "--flows-dir", str(tmp_path / "flows"),
        "--agents-dir", str(tmp_path / "agents"),
        "--runs-dir", str(tmp_path / "runs"),
    ])
    assert result.exit_code != 0
    assert "approve" in result.output.lower() or "reject" in result.output.lower()
