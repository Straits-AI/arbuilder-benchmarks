# ARBuilder LLM Benchmark

LLM benchmarking framework for evaluating coding agents on Stylus smart contract development.

## Overview

The harness wraps an LLM (via OpenRouter), exposes ARBuilder MCP tools, and runs an agent loop against structured tasks. Results are scored across three evaluation layers:

- **L1** — Tool selection accuracy (did the model pick the right tool with the right args?)
- **L2** — Compilation / test success (does generated code compile and pass tests?)
- **L3** — End-to-end task completion with pass^k consistency

Each task runs in a Docker container for reproducibility.

## Quick Start

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add your OPENROUTER_API_KEY
```

### Run L1 Benchmark

```bash
python scripts/run_benchmark.py \
  --layer l1 \
  --model anthropic/claude-sonnet-4 \
  --tasks-dir tasks \
  --output-dir results
```

Results are written to `results/l1_anthropic_claude-sonnet-4.json` and a human-readable summary is printed to stdout.

### Run L3: Agentic Task Completion

```bash
python scripts/run_benchmark.py --layer l3 --model anthropic/claude-sonnet-4

# With pass^k (run each task 3 times)
python scripts/run_benchmark.py --layer l3 --model anthropic/claude-sonnet-4 --repeat 3
```

## Architecture

### Three Evaluation Layers

| Layer | What Is Evaluated | Mode |
|-------|-------------------|------|
| L1 | Tool selection — did the model call the right tool with the right arguments? | Single-turn |
| L2 | Code quality — does generated Stylus code compile and pass unit tests? | Single-turn or agentic |
| L3 | End-to-end task completion — full agentic loop with pass^k consistency | Agentic |

### Two Execution Modes

| Mode | Description |
|------|-------------|
| **Single-turn** | One prompt → one response. Used for L1 tool selection evaluation. |
| **Agentic** | Full agent loop where the model can call tools iteratively until task complete. Used for L2/L3. |

### Component Map

```
ARBuilder-benchmarks/
├── pyproject.toml
├── harness/
│   ├── agent.py               # Core agent loop (AgentHarness)
│   ├── docker_env.py          # Per-task Docker container manager (DockerEnvironment)
│   ├── providers.py           # LLM provider (OpenRouter)
│   ├── task_loader.py         # YAML task loader (BenchmarkTask dataclass)
│   ├── trajectory.py          # Conversation/tool-call logging
│   └── tools/
│       ├── registry.py        # Unified tool registry
│       ├── arbuilder_defs.py  # All 19 ARBuilder tool definitions (OpenAI format)
│       ├── base_tools.py      # Low-level Docker tools (bash, file_read, file_write, file_search)
│       └── mcp_client.py      # MCP client (stdio transport, proxies tool calls from ARBuilder server)
├── evaluation/
│   ├── tool_match.py          # L1 tool selection evaluator (L1Result, evaluate_tool_selection)
│   ├── execution.py           # L2 execution evaluator (L2Result, evaluate_execution)
│   └── report.py              # Report generation (L1Report)
├── tasks/                     # L1/L2/L3 task definitions (YAML)
├── docker/                    # Docker base image for task sandboxing
├── scripts/
│   └── run_benchmark.py       # CLI entry point
└── tests/                     # pytest test suite
```

## Usage Examples

### Run L1 with a specific API key

```bash
python scripts/run_benchmark.py \
  --layer l1 \
  --model openai/gpt-4o \
  --api-key sk-or-... \
  --tasks-dir tasks \
  --output-dir results
```

### Run the full test suite

```bash
pytest tests/ -v
```

### Load and inspect a saved report

```python
import json
from pathlib import Path

data = json.loads(Path("results/l1_anthropic_claude-sonnet-4.json").read_text())
print(f"Overall accuracy: {data['overall_accuracy']:.1%}")
print(f"By category: {data['by_category']}")
```

## Task Format (YAML)

Each task lives in its own directory as `task.yaml`. Optional fields default as shown:

```yaml
id: l1-tool-001
layer: L1                          # L1 | L2 | L3
category: tool_selection
difficulty: easy                   # easy | medium | hard
prompt: "Which tool generates Stylus code?"
expected_tools:
  - name: generate_stylus_code
    required: true
validation:
  fail_to_pass: []
  pass_to_pass: []
docker_image: arbuilder-bench/stylus-base:latest
setup_commands: []
```

If a `workspace/` directory exists alongside `task.yaml`, its path is automatically resolved into `BenchmarkTask.workspace_dir`.

## Implemented Components

| Component | File | Description |
|-----------|------|-------------|
| Agent Loop | `harness/agent.py` | Core agentic coding loop with tool execution and trajectory recording |
| Docker Environment | `harness/docker_env.py` | Per-task container lifecycle: create, execute, copy_file, destroy; context manager support |
| LLM Provider | `harness/providers.py` | OpenRouter HTTP client |
| Task Loader | `harness/task_loader.py` | YAML-based task loader with `BenchmarkTask` dataclass |
| Trajectory Logger | `harness/trajectory.py` | Records agent conversations and tool calls |
| Tool Registry | `harness/tools/registry.py` | Maps tool names to schemas and handlers |
| ARBuilder Tool Defs | `harness/tools/arbuilder_defs.py` | All 19 ARBuilder MCP tools in OpenAI format |
| Base Tools | `harness/tools/base_tools.py` | Low-level Docker-env tools: bash, file_read, file_write, file_search |
| MCP Client | `harness/tools/mcp_client.py` | Connects to ARBuilder MCP server via stdio; loads and proxies tool calls |
| L1 Evaluator | `evaluation/tool_match.py` | Tool selection scoring (precision, recall, arg completeness) |
| L2 Evaluator | `evaluation/execution.py` | Compilation and test pass rate scoring (L2Result, evaluate_execution) |
| L1 Report | `evaluation/report.py` | Aggregated report with per-category accuracy and false call rate |
| CLI Runner | `scripts/run_benchmark.py` | Command-line entry point for running benchmarks |

## ARBuilder Tool Coverage (19 tools)

| Module | Tools |
|--------|-------|
| M1 Stylus | `get_stylus_context`, `generate_stylus_code`, `ask_stylus`, `generate_tests`, `get_workflow`, `validate_stylus_code` |
| M2 SDK / Bridge | `generate_bridge_code`, `generate_messaging_code`, `ask_bridging` |
| M3 dApp | `generate_backend`, `generate_frontend`, `generate_indexer`, `generate_oracle`, `orchestrate_dapp` |
| M4 Orbit | `generate_orbit_config`, `generate_orbit_deployment`, `generate_validator_setup`, `ask_orbit`, `orchestrate_orbit` |

## Tech Stack

Python 3.11+, httpx, PyYAML, Docker SDK for Python, MCP Python SDK, pytest

## Design Spec

See [`arbuilder_llm_benchmarking.docx`](arbuilder_llm_benchmarking.docx) for the full design specification.
