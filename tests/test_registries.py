from graphet.registry import FunctionRegistry, StateRegistry


def test_function_registry_round_trip():
    registry = FunctionRegistry()

    async def sample(ctx):
        return None

    registry.register("sample", sample)
    assert registry.get("sample") is sample


def test_state_registry_optional_lookup():
    registry = StateRegistry()

    class DemoState:
        pass

    registry.register("DemoState", DemoState)
    assert registry.get_optional("DemoState") is DemoState
    assert registry.get_optional(None) is None
