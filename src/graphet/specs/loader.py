"""Helpers for loading YAML workflow specs into typed models."""

from __future__ import annotations


from pathlib import Path

import yaml

from graphet.specs.workflow import WorkflowSpec


def load_workflow_spec(path: str | Path) -> WorkflowSpec:
    """Load and validate a workflow spec from a file path.

    Args:
        path: Path to a YAML workflow spec file.

    Returns:
        The validated :class:`WorkflowSpec`.
    """

    payload = yaml.safe_load(Path(path).read_text())
    return WorkflowSpec.model_validate(payload)


def load_workflow_spec_from_text(text: str) -> WorkflowSpec:
    """Load and validate a workflow spec from YAML text."""

    payload = yaml.safe_load(text)
    return WorkflowSpec.model_validate(payload)
