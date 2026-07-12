"""Convenience decorators that auto-register callables and models.

Usage::

    from graphet.register import register, register_model

    @register_model
    @dataclass
    class Input:
        text: str

    @register
    async def prepare(ctx):
        ctx.state.text = ctx.inputs.text

``WorkflowCompiler`` picks up the default registries automatically, so
YAML specs can resolve ``function: prepare`` and ``input_model: Input``
without any manual ``FunctionRegistry`` / ``StateRegistry`` wiring.

Explicit registries still work when isolation matters::

    compiler = WorkflowCompiler(my_func_reg, my_state_reg)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

from graphet.registry.functions import FunctionRegistry
from graphet.registry.states import StateRegistry

RegisteredFunction: TypeAlias = Callable[..., object]

# -- default registries shared by the decorators and the compiler -----------

_default_function_registry = FunctionRegistry()
_default_state_registry = StateRegistry()


def get_default_function_registry() -> FunctionRegistry:
    """Return the shared default function registry."""
    return _default_function_registry


def get_default_state_registry() -> StateRegistry:
    """Return the shared default state registry."""
    return _default_state_registry


def clear_default_registries() -> None:
    """Remove all registered functions and models (useful in tests)."""
    _default_function_registry.clear()
    _default_state_registry.clear()


# -- decorators -------------------------------------------------------------


def register(
    fn: RegisteredFunction | None = None,
    *,
    name: str | None = None,
) -> RegisteredFunction | Callable[[RegisteredFunction], RegisteredFunction]:
    """Register a callable in the default function registry.

    Can be used as a bare decorator or with an explicit name::

        @register
        async def prepare(ctx): ...

        @register(name="process")
        async def process_fn(ctx): ...
    """

    def _inner(f: RegisteredFunction) -> RegisteredFunction:
        _default_function_registry.register(name or f.__name__, f)
        return f

    if fn is not None:
        return _inner(fn)
    return _inner


def register_model(
    cls: type | None = None,
    *,
    name: str | None = None,
) -> type | Callable[[type], type]:
    """Register a model class in the default state registry.

    Can be used as a bare decorator or with an explicit name::

        @register_model
        @dataclass
        class Input: ...

        @register_model(name="MyState")
        @dataclass
        class AppState: ...
    """

    def _inner(c: type) -> type:
        _default_state_registry.register(name or c.__name__, c)
        return c

    if cls is not None:
        return _inner(cls)
    return _inner
