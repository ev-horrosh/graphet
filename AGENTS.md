# graphet — guide for AI coding assistants

Explicit workflow graphs on pydantic-graph. Steps are plain async Python. Control flow is inspectable; each run writes a folder under `runs/`.

## Install

```bash
uv sync --all-extras --group dev   # from this repo
pip install graphet                # when published
pip install 'graphet[cli]'         # CLI
pip install 'graphet[serve]'       # HTTP server
pip install 'graphet[ai]'          # pydantic-ai (optional agent helpers only)
```

## How to use (imperative — preferred)

1. Define **input / state / output** dataclasses (or Pydantic models).
2. Build an `LLMFlow` with those types.
3. Register **async** steps with `@flow.step()`; they receive `ctx` with `.state`, `.inputs`, `.deps`.
4. Wire the graph: `chain`, `route`, `loop`, `human_gate`, `spread`/`join`, and/or `add_edges`.
5. Always run with **`WorkflowEngine` + `FilePersistence`** — never `flow.build().run()`.

```python
from dataclasses import dataclass
from graphet import LLMFlow, WorkflowEngine
from graphet.persistence import FilePersistence

@dataclass
class MyInput:
    text: str

@dataclass
class MyState:
    label: str = ""

@dataclass
class MyOutput:
    label: str

flow = LLMFlow(
    name="demo",
    state_type=MyState,
    input_type=MyInput,
    output_type=MyOutput,
)

@flow.step()
async def classify(ctx):
    ctx.state.label = "ok" if ctx.inputs.text else "empty"

@flow.step()
async def finish(ctx):
    return MyOutput(label=ctx.state.label)

flow.chain("start", "classify", "finish", "end")

engine = WorkflowEngine(FilePersistence("runs"))
result = await engine.run(flow, input=MyInput(text="hello"))
# result is MyOutput(...); artifacts under runs/demo/run_.../
```

### Route

```python
flow.route(
    name="by_priority",
    selector="state.priority",   # or a callable(ctx) -> str
    routes={"urgent": "handle_urgent", "normal": "handle_normal"},
    fallback="handle_normal",
)
# targets are node names already registered on the flow
flow.add_edges([("start", "by_priority")])
```

### Loop (`draft_critique_revise`)

```python
async def draft(ctx): ...
async def critique(ctx) -> bool:  # True = done / good enough
    ...
async def revise(ctx): ...

flow.loop(
    name="polish",
    type="draft_critique_revise",
    draft=draft,
    critique=critique,
    revise=revise,
    max_iters=3,
    on_fail="finish",
)
```

Also available: `type="extract_validate_repair"` with `extract`, `validate_fn`, `repair`.

### Human gate

```python
flow.human_gate(name="approve", approve_to="send", reject_to="revise")
```

- `engine.run(...)` returns **`None`** when paused.
- Resume: `await engine.resume_human_gate(flow, run_id, node_name="approve", decision="approve"|"reject", edited_state=optional_dict)`.
- Gate payload is under `runs/<workflow>/<run_id>/human_gates/`.

### Parallel branches

```python
flow.spread(name="notify", branches={"email": "do_email", "crm": "do_crm"}, join_to="merge")
flow.join(name="merge", branches=["email", "crm"], reducer=my_reducer)  # policy: all_required only
```

### What gets written on disk

Each run creates `runs/<flow.name>/<run_id>/` with roughly:

- `events.jsonl` — audit trail  
- `state.json`, `input.json`, `output.json`  
- `checkpoint.json` — for resume  
- `human_gates/`, `branches/` when used  

Inspect the folder to debug; that is a core part of the library.

## YAML path (optional)

1. `@register` / `@register_model` on functions and models (names must match YAML).
2. `load_workflow_spec("workflow.yaml")`
3. `WorkflowCompiler().compile(spec)`
4. `await WorkflowEngine(FilePersistence("runs")).run(flow, input=...)`

## Core nodes (use these first)

| API | Role |
|-----|------|
| `flow.step()` | async work unit |
| `flow.route(...)` | branch by selector |
| `flow.loop(...)` | draft/critique/revise or extract/validate/repair |
| `flow.human_gate(...)` | pause for approve/reject |
| `flow.spread()` / `flow.join()` | fan-out / fan-in |

Do **not** use `sequential_loop`, `orchestrator_worker`, or `subflow` unless the user asks.

## Imports

```python
from graphet import (
    LLMFlow,
    WorkflowEngine,
    WorkflowCompiler,
    FunctionRegistry,
    StateRegistry,
    load_workflow_spec,
    FlowTestHarness,
)
from graphet.persistence import FilePersistence
from graphet.register import register, register_model
```

## Anti-patterns

- Do **not** call `flow.build().run()` — use `WorkflowEngine.run(flow, ...)`.
- Steps must be **`async def`**.
- Route/edge targets are **node names**, not arbitrary Python function names (unless the node was registered under that name).
- YAML `function:` values must match `@register` names exactly.
- After a human gate, handle `None` and resume explicitly.
- This is **local file persistence**, not a durable distributed runner.

## Testing

```python
from graphet import FlowTestHarness

async with FlowTestHarness(flow) as h:
    path = await h.dry_run(input=MyInput(text="x"))  # node names visited
    out = await h.run(input=MyInput(text="x"))
```

## Optional CLI / serve

```bash
graphet run <workflow> ...      # needs graphet[cli]
graphet-serve --flows flows/    # needs graphet[serve]
```

## Scope note (v0.1.0)

Library-first release: package + tests + this guide. Extra human docs/examples may live only in the full repo checkout and are not required to use the API above.
