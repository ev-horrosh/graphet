"""Testing utilities for graphet workflows.

Provides :class:`FlowTestHarness` for dry-run tracing, intermediate state
snapshots, and pre-seeded state injection.
"""

from __future__ import annotations

import copy
import shutil
import tempfile
from typing import Any

from graphet.persistence import FilePersistence
from graphet.runtime.engine import WorkflowEngine

class FlowTestHarness:
    """Test helper for inspecting and asserting on workflow execution.

    Usage::

        harness = FlowTestHarness(flow)

        # Dry-run — trace the static execution path
        assert await harness.dry_run() == ["start", "extract", "finish", "end"]

        # Run with intermediate state snapshots
        result, snapshots = await harness.run(input=DemoInput(text="hello"))
        assert snapshots["extract"].text == "hello"
        assert snapshots["finish"].text == "hello"

        # Pre-seeded state
        harness = FlowTestHarness(flow, initial_state=DemoState(text="seeded"))
        result, _ = await harness.run()
    """

    def __init__(
        self,
        flow: Any,
        persistence: Any | None = None,
        initial_state: Any | None = None,
        *,
        _cleanup_dir: str | None = None,
    ) -> None:
        """Initialize the test harness.

        Args:
            flow: Compiled :class:`LLMFlow` instance to test.
            persistence: Persistence backend (defaults to ``FilePersistence``
                with a temporary directory).
            initial_state: Optional pre-seeded state to inject before run.
        """

        self.flow = flow
        self._cleanup_dir: str | None = _cleanup_dir
        if persistence is not None:
            self.persistence = persistence
            self._owns_persistence = False
        else:
            self._cleanup_dir = tempfile.mkdtemp(prefix="graphet_test_")
            self.persistence = FilePersistence(base_dir=self._cleanup_dir)
            self._owns_persistence = True
        self.initial_state = initial_state

    async def __aenter__(self) -> FlowTestHarness:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: object | None = None,
    ) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Remove the temporary run directory if one was created."""
        if self._owns_persistence and self._cleanup_dir is not None:
            dir_path = self._cleanup_dir
            self._cleanup_dir = None
            shutil.rmtree(dir_path, ignore_errors=True)

    async def dry_run(self, input: Any = None) -> list[str]:
        """Walk the static graph without calling any step functions.

        Args:
            input: Optional input payload (not consumed, but accepted for
                API consistency with :meth:`run`).

        Returns:
            Ordered list of node names from ``start`` to ``end``.
        """

        path: list[str] = ["start"]
        current = "start"
        while current != "end":
            next_nodes = self.flow.next_nodes(current)
            if not next_nodes:
                break
            current = next_nodes[0]
            path.append(current)
        return path

    async def run(
        self,
        input: Any = None,
        deps: Any = None,
    ) -> tuple[object | None, dict[str, object]]:
        """Execute the workflow and capture intermediate state snapshots.

        Args:
            input: Optional workflow input payload.
            deps: Optional dependency container.

        Returns:
            ``(result, snapshots)`` where ``snapshots`` maps each node name
            to a shallow copy of the workflow state after that node executed.
        """

        snapshots: dict[str, object] = {}
        engine = WorkflowEngine(persistence=self.persistence)

        @engine.after_node
        async def capture(ctx: Any, node: Any, result: object) -> None:
            snapshots[node.name] = copy.copy(ctx.state)

        flow_result = await engine.run(
            self.flow,
            input=input,
            deps=deps,
            initial_state=self.initial_state,
        )
        return flow_result, snapshots
