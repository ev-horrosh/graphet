"""JSON serialization helpers for run artifacts and event logs."""

from __future__ import annotations


import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def to_jsonable(value: Any) -> Any:
    """Convert supported Python objects into JSON-serializable values."""

    if value is None:
        return None
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        if isinstance(value, type):
            return value.__name__
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return {
            key: to_jsonable(val)
            for key, val in vars(value).items()
            if not key.startswith("_")
        }
    return repr(value)


def write_json(path: Path, payload: Any) -> None:
    """Write a pretty-printed JSON file to disk."""

    path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True))


def append_jsonl(path: Path, payload: Any) -> None:
    """Append one JSON-encoded line to a JSONL file."""

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_jsonable(payload), sort_keys=True))
        handle.write("\n")
