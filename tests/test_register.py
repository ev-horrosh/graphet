"""Tests for @register and @register_model decorators."""

import asyncio
from dataclasses import dataclass

from graphet import (
    WorkflowCompiler,
    WorkflowEngine,
    load_workflow_spec_from_text,
    register,
    register_model,
)
from graphet.compiler.validators import WorkflowValidationError
from graphet.persistence import FilePersistence
from graphet.register import get_default_function_registry, get_default_state_registry
from graphet.registry.functions import FunctionRegistry
from graphet.registry.states import StateRegistry


def _clear_defaults():
    get_default_function_registry()._functions.clear()
    get_default_state_registry()._types.clear()


def test_register_decorator_adds_to_default_registry():
    _clear_defaults()

    @register
    async def my_fn(ctx):
        pass

    fn = get_default_function_registry().get("my_fn")
    assert fn is my_fn


def test_register_with_explicit_name():
    _clear_defaults()

    @register(name="explicit_name")
    async def actual_name(ctx):
        pass

    fn = get_default_function_registry().get("explicit_name")
    assert fn is actual_name

    import pytest
    with pytest.raises(KeyError):
        get_default_function_registry().get("actual_name")


def test_register_model_decorator_adds_to_default_registry():
    _clear_defaults()

    @register_model
    @dataclass
    class MyModel:
        x: int = 0

    cls = get_default_state_registry().get("MyModel")
    assert cls is MyModel


def test_register_model_with_explicit_name():
    _clear_defaults()

    @register_model(name="RenamedModel")
    @dataclass
    class OriginalName:
        y: str = ""

    cls = get_default_state_registry().get("RenamedModel")
    assert cls is OriginalName

    import pytest
    with pytest.raises(KeyError):
        get_default_state_registry().get("OriginalName")


def test_compiler_fallback_uses_default_registries(tmp_path):
    _clear_defaults()

    async def scenario():
        @register_model
        @dataclass
        class Inp:
            text: str

        @register_model
        @dataclass
        class St:
            text: str = ""

        @register_model
        @dataclass
        class Out:
            result: str | None = None

        @register
        async def upper(ctx):
            ctx.state.text = ctx.inputs.text.upper()

        @register(name="finish")
        async def finish_fn(ctx):
            return Out(result=ctx.state.text)

        spec = load_workflow_spec_from_text("""
    name: compiler_fallback_test
    state_model: St
    input_model: Inp
    output_model: Out
    nodes:
      upper:
        type: step
        function: upper
      finish:
        type: step
        function: finish
    edges:
      - from: start
        to: upper
      - from: upper
        to: finish
      - from: finish
        to: end
    """)
        flow = WorkflowCompiler().compile(spec)
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=Inp(text="hello"))
        assert result.result == "HELLO"

    asyncio.run(scenario())


def test_compiler_explicit_registry_still_works(tmp_path):
    _clear_defaults()

    async def scenario():
        fr = FunctionRegistry()
        sr = StateRegistry()

        @dataclass
        class ExpState:
            val: str = ""

        @dataclass
        class ExpInput:
            val: str

        @dataclass
        class ExpOutput:
            val: str | None = None

        sr.register("ExpState", ExpState)
        sr.register("ExpInput", ExpInput)
        sr.register("ExpOutput", ExpOutput)

        async def explicit_step(ctx):
            ctx.state.val = ctx.inputs.val

        fr.register("explicit_step", explicit_step)

        async def explicit_finish(ctx):
            return ExpOutput(val=ctx.state.val)

        fr.register("explicit_finish", explicit_finish)

        spec = load_workflow_spec_from_text("""
    name: explicit_registry_test
    state_model: ExpState
    input_model: ExpInput
    output_model: ExpOutput
    nodes:
      step:
        type: step
        function: explicit_step
      finish:
        type: step
        function: explicit_finish
    edges:
      - from: start
        to: step
      - from: step
        to: finish
      - from: finish
        to: end
    """)
        flow = WorkflowCompiler(function_registry=fr, state_registry=sr).compile(spec)
        engine = WorkflowEngine(persistence=FilePersistence(base_dir=tmp_path))
        result = await engine.run(flow, input=ExpInput(val="explicit"))
        assert result.val == "explicit"

    asyncio.run(scenario())


def test_compiler_without_decorator_raises_for_unknown_function():
    _clear_defaults()

    @register_model
    @dataclass
    class St:
        x: int = 0

    spec = load_workflow_spec_from_text("""
name: unknown_fn_test
state_model: St
nodes:
  step:
    type: step
    function: definitely_not_registered
edges:
  - from: start
    to: step
  - from: step
    to: end
""")
    import pytest
    with pytest.raises(WorkflowValidationError):
        WorkflowCompiler().compile(spec)
