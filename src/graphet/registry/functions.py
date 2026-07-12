"""Registry for workflow callables referenced by declarative specs."""

from __future__ import annotations


from collections.abc import Callable
from typing import TypeAlias

RegisteredFunction: TypeAlias = Callable[..., object]


class FunctionRegistry:
    """Store named Python callables for workflow compilation."""

    def __init__(self) -> None:
        """Create an empty function registry."""

        self._functions: dict[str, RegisteredFunction] = {}

    def register(self, name: str, fn: RegisteredFunction) -> None:
        """Register a callable under a unique name.

        Args:
            name: Public name used by workflow specs.
            fn: Callable to associate with ``name``.

        Raises:
            ValueError: If ``name`` is already registered.
        """

        if name in self._functions:
            raise ValueError(f"Function already registered: {name}")
        self._functions[name] = fn

    def get(self, name: str) -> RegisteredFunction:
        """Look up a previously registered callable by name."""

        try:
            return self._functions[name]
        except KeyError as exc:
            raise KeyError(f"Unknown function: {name}") from exc

    def clear(self) -> None:
        """Remove all registered callables."""

        self._functions.clear()

    def __contains__(self, name: str) -> bool:
        """Return whether a callable name is registered."""

        return name in self._functions
