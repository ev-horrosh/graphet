"""Registry for named model and state types used by workflow specs."""

from __future__ import annotations


from typing import Any


class StateRegistry:
    """Store named Python types for workflow compilation."""

    def __init__(self) -> None:
        """Create an empty state-type registry."""

        self._types: dict[str, type[Any]] = {}

    def register(self, name: str, value: type[Any]) -> None:
        """Register a type under a unique name.

        Args:
            name: Public name used by workflow specs.
            value: Python type to associate with ``name``.

        Raises:
            ValueError: If ``name`` is already registered.
        """

        if name in self._types:
            raise ValueError(f"Type already registered: {name}")
        self._types[name] = value

    def get(self, name: str) -> type[Any]:
        """Look up a previously registered type by name."""

        try:
            return self._types[name]
        except KeyError as exc:
            raise KeyError(f"Unknown type: {name}") from exc

    def get_optional(self, name: str | None) -> type[Any] | None:
        """Resolve an optional type name, returning ``None`` when absent."""

        if name is None:
            return None
        return self.get(name)

    def clear(self) -> None:
        """Remove all registered types."""

        self._types.clear()

    def __contains__(self, name: str) -> bool:
        """Return whether a type name is registered."""

        return name in self._types
