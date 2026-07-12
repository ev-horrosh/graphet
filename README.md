# graphet

`graphet` is a workflow library for building explicit, auditable flows — **built on [pydantic-graph](https://github.com/pydantic/pydantic-graph)**.

It wraps Pydantic Graph's builder API with a developer-friendly layer: typed state, YAML specs, file-backed run artifacts, and control-flow primitives (routes, loops, human gates, spread/join). Steps are plain async Python callables — any work, including (but not limited to) LLM calls.

Define workflows two ways:
- **Python** — `LLMFlow` with decorators and explicit edges
- **YAML** — `WorkflowSpec` compiled through registries

The value is not "agent magic." Control flow is explicit, inspectable, and persisted to disk as real run artifacts.

## Built on pydantic-graph

`graphet` does not replace pydantic-graph. It adds:
- higher-level node types (route, loop, human gate, spread/join)
- YAML compilation with registry validation
- its own file persistence and `events.jsonl` audit trail
- CLI and HTTP server for local operation

Graph construction still goes through pydantic-graph's `GraphBuilder` under the hood.

## Quickstart

This repo is `uv`-first. Requires Python 3.13+.

```bash
uv sync --all-extras --group dev
uv run pytest
```

Usage patterns for agents and developers: **`AGENTS.md`**.

**AI assistants / how to use:** read **`AGENTS.md`** first (golden patterns, route, gate, run folders).

Inspect artifacts under `runs/<flow_name>/run_<timestamp>/`.

## Learn by reading

- **`AGENTS.md`** — how to build and run a flow (for humans and AI assistants)
- **`tests/`** — executable behavior (engine, gates, YAML, CLI, serve)

Examples and longer HTML docs may exist in a full checkout but are not part of the minimal v0.1.0 tree.

## At a glance

```text
Python API or YAML spec
        |
        v
   LLMFlow / WorkflowSpec
        |
        v
 WorkflowCompiler (YAML path only)
        |
        v
   WorkflowEngine
        |
        +--> runtime nodes: step / route / loop / human_gate / spread / join
        |
        v
   FilePersistence
        |
        +--> workflow.json, input.json, state.json, output.json
        +--> events.jsonl, state_snapshots.jsonl, checkpoint.json
        +--> branches/*, human_gates/*
```

## What is implemented (v0.1.0)

- step-based workflows with explicit edges
- route nodes, `draft_critique_revise` and `extract_validate_repair` loops
- `human_gate` pause/resume with edited state
- spread/join with concurrent branch fan-out (`all_required` join policy only)
- YAML loading and compilation through registries
- local file-based persistence and audit events
- crash recovery via `checkpoint.json` and `WorkflowEngine.resume()`
- CLI (`graphet`) and HTTP server (`graphet-serve`, optional extra)
- `FlowTestHarness` for dry-run and snapshot testing

## Current limitations

- durable/distributed orchestration is not implemented
- replay tooling is not implemented
- non-file persistence backends are not in `src/` (postgres examples exist under `examples/playground/`)
- only the `all_required` join policy is supported
- advanced node types (`sequential_loop`, `orchestrator_worker`, `subflow`) work but are not part of the core ladder

## Install extras

```bash
pip install graphet              # core: pydantic, pydantic-graph, pyyaml
pip install 'graphet[ai]'          # pydantic-ai (business email example)
pip install 'graphet[cli]'         # click
pip install 'graphet[serve]'       # fastapi + uvicorn
```

> **Install:** `pip install graphet` when published; until then install from this repo (`uv sync` / `pip install -e .`).

## Project layout

```text
src/graphet/
  flow.py, context.py, node.py
  specs/          # YAML models and loader
  registry/       # function and state registries
  compiler/       # validation + compilation
  runtime/        # engine and node runners
  persistence/    # file-backed run storage
  cli.py, serve.py, testing.py
tests/
```

## Developer loop

```bash
uv sync --all-extras --group dev
uv run pytest
uv build --sdist
```

## Status

**v0.1.0** — first public beta. Runnable local MVP, not a finished orchestration platform. API may evolve.