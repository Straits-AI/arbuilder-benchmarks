# ARBuilder LLM Benchmark

A standalone benchmarking framework that evaluates LLMs on real Arbitrum Stylus development tasks using an agentic coding harness.

## Overview

The harness wraps an LLM (via OpenRouter), exposes ARBuilder MCP tools, and runs an agent loop. Three evaluation layers score:

- **L1** — Tool selection accuracy (did the model pick the right tool?)
- **L2** — Compilation / test success (does generated code compile and pass tests?)
- **L3** — End-to-end task completion with pass^k consistency

Each task runs in a Docker container for reproducibility.

## Tech Stack

Python 3.11+, httpx, PyYAML, Docker SDK for Python, MCP Python SDK, pytest

## Project Structure

```
ARBuilder-benchmarks/
├── pyproject.toml
├── harness/
│   ├── providers.py           # LLM provider (OpenRouter)
│   ├── trajectory.py          # Conversation/tool-call logging
│   └── tools/
│       ├── registry.py        # Unified tool registry
│       └── arbuilder_defs.py  # All 19 ARBuilder tool definitions (OpenAI format)
├── evaluation/                # L1/L2/L3 evaluators and report generation
├── tasks/                     # L1/L2/L3 task definitions (YAML)
├── docker/                    # Docker base image for task sandboxing
├── scripts/                   # CLI entry points
└── tests/                     # pytest test suite
```

## Implemented Components

| Component | File | Description |
|-----------|------|-------------|
| LLM Provider | `harness/providers.py` | OpenRouter HTTP client |
| Trajectory Logger | `harness/trajectory.py` | Records agent conversations and tool calls |
| Tool Registry | `harness/tools/registry.py` | Maps tool names to schemas and handlers |
| ARBuilder Tool Defs | `harness/tools/arbuilder_defs.py` | All 19 ARBuilder MCP tools in OpenAI format |

## ARBuilder Tool Coverage (19 tools)

| Module | Tools |
|--------|-------|
| M1 Stylus | `get_stylus_context`, `generate_stylus_code`, `ask_stylus`, `generate_tests`, `get_workflow`, `validate_stylus_code` |
| M2 SDK / Bridge | `generate_bridge_code`, `generate_messaging_code`, `ask_bridging` |
| M3 dApp | `generate_backend`, `generate_frontend`, `generate_indexer`, `generate_oracle`, `orchestrate_dapp` |
| M4 Orbit | `generate_orbit_config`, `generate_orbit_deployment`, `generate_validator_setup`, `ask_orbit`, `orchestrate_orbit` |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add your OPENROUTER_API_KEY
```

## Running Tests

```bash
pytest tests/ -v
```
