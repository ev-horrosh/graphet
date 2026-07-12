from graphet.specs import load_workflow_spec_from_text


def test_yaml_loader_returns_typed_spec():
    spec = load_workflow_spec_from_text(
        """
name: demo
state_model: DemoState
nodes:
  extract:
    type: step
    function: extract
edges:
  - from: start
    to: extract
  - from: extract
    to: end
"""
    )
    assert spec.name == "demo"
    assert spec.state_model == "DemoState"
    assert spec.edges[0].from_ == "start"
