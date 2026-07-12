"""Helpers shared across runtime execution paths."""

from __future__ import annotations


import inspect
from dataclasses import is_dataclass
from typing import Any, Awaitable, TypeAlias

from pydantic import BaseModel

from graphet.context import RuntimeStepContext

AwaitableValue: TypeAlias = Awaitable[Any] | Any


def single_next(flow: object, source: str) -> str:
    """Return the only valid next node for a linear execution step."""

    next_nodes = flow.next_nodes(source)
    if not next_nodes:
        if source == "end":
            return "end"
        raise RuntimeError(f"No outgoing edge from {source!r}")
    if len(next_nodes) > 1:
        raise RuntimeError(f"Node {source!r} has multiple outgoing edges; use a route node instead")
    return next_nodes[0]


def branch_next(flow: object, source: str, join_to: str) -> str:
    """Return the next node inside a spread branch.

    Branch-local step nodes may omit an explicit outgoing edge when they should
    terminate implicitly at the join node.
    """

    next_nodes = flow.next_nodes(source)
    if not next_nodes:
        return join_to
    if len(next_nodes) > 1:
        raise RuntimeError(f"Branch node {source!r} has multiple outgoing edges; use a route node instead")
    return next_nodes[0]


def hydrate_type(expected_type: type | None, payload: object) -> object:
    """Hydrate persisted JSON-like data back into a runtime type."""

    if payload is None or expected_type is None:
        return payload
    if isinstance(expected_type, type) and issubclass(expected_type, BaseModel):
        return expected_type.model_validate(payload)
    if is_dataclass(expected_type):
        if not isinstance(payload, dict):
            raise TypeError(f"Expected dict payload to hydrate {expected_type!r}")
        return expected_type(**payload)
    if isinstance(expected_type, type):
        try:
            return expected_type(payload)
        except TypeError:
            pass
    return payload


def resolve_selector(ctx: RuntimeStepContext, selector: str) -> Any:
    """Resolve a dotted selector like ``state.intent`` against runtime context."""

    value: Any = ctx
    for part in selector.split("."):
        if value is None:
            return None
        value = getattr(value, part)
    return value


def is_approved(critique_result: Any) -> bool:
    """Normalize critique/validation results into a yes-or-no decision."""

    if isinstance(critique_result, bool):
        return critique_result
    if isinstance(critique_result, dict):
        for key in ("approved", "valid", "ok"):
            if key in critique_result:
                return bool(critique_result[key])
    for key in ("approved", "valid", "ok"):
        if hasattr(critique_result, key):
            return bool(getattr(critique_result, key))
    return bool(critique_result)


async def maybe_await(value: AwaitableValue) -> Any:
    """Await the value when needed, otherwise return it unchanged."""

    if inspect.isawaitable(value):
        return await value
    return value
