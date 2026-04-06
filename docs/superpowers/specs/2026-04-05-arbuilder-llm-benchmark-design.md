# ARBuilder LLM Benchmark — Design Spec

## Purpose

A standalone benchmarking framework that measures how well LLMs perform real Stylus development tasks in an agentic coding environment. Answers the question: "Which model works best for my Stylus development workflow?"

Designed to:
- Measure **agentic task completion** on real Stylus workflows (debugging, creation, testing, deployment)
- Produce **verifiable outcomes** (compilation success, test pass rates)
- Test **feedback loop robustness** (can the agent recover from compiler errors?)
- Generate **stable, reproducible scores** that correlate with practical model improvement goals
- Compare models **with and without ARBuilder** to quantify ARBuilder's value-add

This is a separate project from ARBuilder. It connects to ARBuilder as an external MCP server.

## Prior Art & Design Influences

| Benchmark | Pattern adopted |
|-----------|----------------|
| **SWE-bench** | fail-to-pass / pass-to-pass test splitting, Docker-per-task isolation, outcome-driven evaluation |
| **BFCL** | Tool name exact match + argument fuzzy match for tool selection evaluation |
| **tau-bench** | pass^k metric for agent consistency/reliability measurement |
| **FeatureBench** | Multi-file, multi-step task design for realistic complexity |
| **Seal-Tools** | Self-refinement evaluation after error feedback |

No existing benchmark covers MCP tool-use for domain-specific (low-resource) programming languages. This fills that gap.

---

## Architecture

### Project Structure

```
ARBuilder-benchmarks/
├── harness/                    # Minimal agentic coding harness
│   ├── agent.py                # Core agent loop
│   ├── providers.py            # LLM provider (OpenRouter, OpenAI-compatible)
│   ├── tools/
│   │   ├── registry.py         # Tool registry — loads definitions, dispatches calls
│   │   ├── base_tools.py       # Low-level: bash, file_read, file_write, file_search
│   │   └── mcp_client.py       # MCP client — connects to ARBuilder's MCP server
│   ├── trajectory.py           # Full conversation/tool-call logging
│   └── docker_env.py           # Docker-per-task environment management
│
├── tasks/                      # Test case definitions
│   ├── l1_tool_selection/      # Layer 1: static tool-call tasks
│   ├── l2_single_tool/         # Layer 2: single-tool execution tasks
│   └── l3_agentic/             # Layer 3: multi-step workflow tasks
│
├── evaluation/                 # Scoring and metrics
│   ├── tool_match.py           # L1: tool name exact match, arg fuzzy match
│   ├── execution.py            # L2: compilation success, output correctness
│   ├── task_completion.py      # L3: end-to-end pass/fail, pass^k consistency
│   └── report.py               # Aggregate scores, generate reports
│
├── docker/                     # SWE-bench-style task environments
│   ├── base/                   # Base Stylus dev image
│   └── tasks/                  # Per-task Dockerfiles if needed
│
└── scripts/
    ├── run_benchmark.py        # CLI entry point
    └── create_task.py          # Helper to author new test cases
```

### Two Modes of Operation

| Mode | Tools available | Purpose |
|------|----------------|---------|
| **With ARBuilder** | 19 MCP tools + bash + file ops | Test how well the LLM leverages ARBuilder's RAG + templates |
| **Without ARBuilder** | bash + file ops only | Baseline — raw LLM ability on Stylus tasks |

The delta between modes directly measures ARBuilder's value-add per model.

Note: L1 (tool selection) only applies to "with ARBuilder" mode since it evaluates MCP tool selection. L2 and L3 apply to both modes — in "without ARBuilder" mode, the agent uses only bash + file tools to accomplish the same tasks, like SWE-bench's standard setup.

---

## Agent Harness

### Core Agent Loop

Implemented in `harness/agent.py` as `AgentHarness`.

```python
# Pseudocode
while turns < max_turns:
    response = llm.chat(messages, tools=available_tools)

    if response.has_tool_calls:
        for call in response.tool_calls:
            result = tool_registry.execute(call.name, call.args)
            trajectory.log(call, result)
            messages.append(tool_result(call.id, result))

    elif response.is_done:
        trajectory.finalize("completed")
        break

trajectory.finalize("max_turns")
trajectory.save()
```

- `AgentHarness(provider, registry, max_turns=15, system_prompt=SYSTEM_PROMPT)`
- `harness.run(task_id, prompt, mode, temperature=0)` returns a `Trajectory`
- Tool exceptions are caught and fed back as `"Error: {e}"` so the agent can self-correct
- Outcomes: `"completed"` (text response received) or `"max_turns"` (loop exhausted)
- Temperature default 0 for reproducibility
- All tool calls executed inside the Docker container (bash, file ops) or via MCP client (ARBuilder tools)

### LLM Provider

Single provider class wrapping OpenRouter's OpenAI-compatible `/chat/completions` endpoint with `tools` parameter. Supports any model available on OpenRouter (GPT-4o, Claude, DeepSeek, Qwen, etc.) through one interface.

Behaviors:
- Retries with exponential backoff on 429/5xx
- Tracks token usage and latency per call
- Temperature configurable per benchmark run

### Tool Registry

Two tool sources, unified under one dispatch interface:

**Base tools** (always available):

| Tool | Purpose |
|------|---------|
| `bash` | Execute shell commands in the Docker container |
| `file_read` | Read file contents |
| `file_write` | Write/create files |
| `file_search` | Grep/glob for files |

**MCP tools** (ARBuilder mode only):
- Connects to ARBuilder's MCP server as a client
- Dynamically loads tool definitions from the server's `tools/list` response
- Converts MCP tool schemas to OpenAI function-calling format
- Routes calls through MCP protocol

### Docker Environment

SWE-bench-style isolation:
- **Base image** (`arbuilder-bench/stylus-base`): Rust 1.91.0, cargo-stylus, wasm32 target, alloy/stylus-sdk crates pre-cached
- Each task gets a fresh container from the base image
- Setup commands copy task-specific files into `/workspace/`
- `bash` tool executes inside the container via `docker exec`
- Container is destroyed after the task completes

### Trajectory Logging

Every run produces a structured JSON trajectory:

```json
{
  "task_id": "debug-storage-mapping-001",
  "model": "anthropic/claude-sonnet-4",
  "mode": "with_arbuilder",
  "turns": [
    {
      "role": "assistant",
      "content": "Let me analyze the contract...",
      "tool_calls": [
        {"name": "ask_stylus", "args": {"question": "..."}, "id": "tc_1"}
      ],
      "timestamp": "...",
      "tokens": {"prompt": 1200, "completion": 340}
    },
    {
      "role": "tool",
      "tool_call_id": "tc_1",
      "content": "...",
      "latency_ms": 2300
    }
  ],
  "total_tokens": 15400,
  "total_latency_ms": 45000,
  "max_turns": 15,
  "outcome": "completed"
}
```

---

## Evaluation Layers

### Layer 1: Tool Selection (Static)

No execution — compare the LLM's tool choice against ground truth.

**Method**: Single-turn. Present task prompt + full tool definitions, extract tool_calls from response.

| Metric | How |
|--------|-----|
| **Tool Name Accuracy** | Exact match on expected tool(s) |
| **Tool Relevance Score** | Precision & recall on expected tool set for multi-tool tasks |
| **Argument Completeness** | Are all required args present? |
| **Argument Quality** | Fuzzy similarity of arg values to expected values |
| **False Call Rate** | Include "no tool needed" test cases — does it call tools when it shouldn't? |

**Scoring**: Per-task pass/fail (correct tools selected with valid args). Aggregated to accuracy per category and overall.

### Layer 2: Single-Tool Execution

Agent calls one tool, we evaluate output quality.

**Method**: Up to 3 turns — initial call + up to 2 feedback-driven retries (e.g., compile error then fix then retry).

| Metric | How |
|--------|-----|
| **Compilation Success** | `cargo check` in Docker container — binary pass/fail |
| **Test Pass Rate** | Fraction of `fail_to_pass` tests passing |
| **Regression Rate** | Fraction of `pass_to_pass` tests still passing |
| **Recovery Rate** | If first attempt fails compilation, does retry succeed? |
| **Output Relevance** | For Q&A tools: keyword match + optional LLM-as-judge |

**Scoring**: Primary = compilation success + test pass rate. Recovery rate is secondary/diagnostic.

### Layer 3: Multi-Step Agentic Tasks

Full agent loop — LLM drives the entire workflow.

**Method**: Up to N turns (configurable, default 15). Agent chooses tools, gets results, iterates.

| Metric | How |
|--------|-----|
| **Task Completion** | Binary — all `fail_to_pass` tests pass AND no `pass_to_pass` regressions |
| **pass^k** | Run same task k times (default k=3), score = fraction where ALL k pass |
| **Turn Efficiency** | Turns used vs. optimal path |
| **Tool Trajectory Accuracy** | Compare tool sequence against reference trajectory |
| **Cost Efficiency** | Total tokens x per-token cost |

**Scoring**: Primary = task completion rate and pass^k. Turn efficiency and cost are secondary.

### Report Format

```
Model: anthropic/claude-sonnet-4
Mode: with_arbuilder

L1 Tool Selection:
  Overall Accuracy: 87.5% (35/40)
  By Category: debugging=90%, creation=85%, bridging=80%, orbit=90%, dapp=85%

L2 Single-Tool Execution:
  Compilation Rate: 82.0%
  Test Pass Rate: 74.0%
  Recovery Rate: 60.0%

L3 Agentic Tasks:
  Task Completion: 65.0% (13/20)
  pass^3 Consistency: 50.0%
  Avg Turns: 8.2 (optimal: 5.1)
  Avg Cost: $0.42/task
```

Cross-model comparison table is the main deliverable.

---

## Task Data Design

### Task Categories

| Category | What it tests | Example tasks | Est. count |
|----------|--------------|---------------|------------|
| **Contract Creation** | Generate a working contract from a spec | ERC20, ERC721, voting, staking, multisig, escrow | 8-10 |
| **Bug Fixing** | Fix a broken contract given symptoms | Storage bugs, borrow checker, SDK migration, event bugs | 8-10 |
| **Feature Addition** | Add functionality to existing contract | Access control, new endpoint, oracle integration | 6-8 |
| **Testing** | Generate tests for an existing contract | Unit tests, edge cases, fuzz inputs | 4-6 |
| **dApp Scaffolding** | Build multi-component projects | Contract + frontend, contract + backend + indexer | 4-6 |
| **Bridging & Cross-chain** | L1<>L2 bridging, messaging | ETH bridge, ERC20 bridge, retryable tickets | 4-6 |
| **Orbit Deployment** | Chain config and deployment | Custom gas token, AnyTrust setup | 3-4 |

**Total: ~40-50 tasks** for the initial benchmark.

### Task Directory Structure

```
tasks/l3_agentic/contract-creation/erc20-basic-001/
├── task.yaml              # Task definition (prompt, metadata, expected tools)
├── docker-setup.sh        # Container preparation commands
├── workspace/             # Initial files the agent starts with
│   ├── Cargo.toml
│   ├── Stylus.toml
│   ├── rust-toolchain.toml
│   └── src/
│       ├── lib.rs         # Empty or partial depending on task type
│       └── main.rs
├── tests/                 # Hidden tests for evaluation (NOT visible to agent)
│   └── test_erc20.rs
├── ground_truth/          # Reference solution (not shown to agent)
│   └── lib.rs
└── evaluation.yaml        # What to check
```

### Task Definition Format

```yaml
id: "debug-storage-mapping-001"
layer: "l3_agentic"
category: "debugging"
difficulty: "medium"

prompt: |
  Fix the following Stylus contract. The `get_balance` function returns 0
  even after `deposit` is called. Here is the contract code:
  ... (contract source)

docker_image: "arbuilder-bench/stylus-base:latest"
setup_commands:
  - "cp /task/contract/* /workspace/"

# Ground truth for L1 scoring
expected_tools:
  - name: "ask_stylus"
    required_args: ["question"]
  - name: "validate_stylus_code"
    required_args: ["code"]

# Ground truth for L2/L3 scoring
validation:
  compilation: true
  tests:
    fail_to_pass:
      - "test_deposit_updates_balance"
    pass_to_pass:
      - "test_initial_balance_zero"
```

### Task Authoring Sources

In priority order:

1. **Real ARBuilder usage patterns** — common queries, typical contract patterns, real Stylus bugs (SDK 0.9 to 0.10 migration, borrow checker, storage mapping)
2. **ARBuilder templates and test fixtures** — use existing patterns as expected outputs
3. **Manually authored edge cases** — distractor-heavy prompts, ambiguous specs, "no tool needed" cases

### Difficulty Levels

| Difficulty | Criteria | Example |
|------------|----------|---------|
| **Easy** | Single file, clear spec, common pattern | Basic ERC20, simple storage bug |
| **Medium** | Multiple concerns, some ambiguity, SDK-specific knowledge | Cross-contract calls, event + error patterns |
| **Hard** | Multi-file, requires planning, edge cases | Full dApp scaffold, AnyTrust deployment, SDK migration |

### Anti-contamination

- Stylus is already low-resource (limited training data)
- Test contracts use unique variable names and business logic
- Bug fixing tasks introduce novel bugs, not well-known patterns
- Task set can be refreshed over time (versioned releases)

---

## Delivery Timeline

| Milestone | Date | Deliverable |
|-----------|------|-------------|
| **L1: Tool Selection Benchmark** | April 6 | Harness core (agent loop, provider, tool registry), L1 tasks (~40 prompts with ground truth), L1 evaluator, initial results |
| **L2: Single-Tool Execution** | April 10 | Docker base image, L2 tasks with compilation tests, L2 evaluator with recovery rate, execution results |
| **L3: Full Agentic Tasks** | April 15 | L3 tasks with fail-to-pass/pass-to-pass tests, pass^k evaluation, multi-model comparison report |

---

## Open Questions

- **MCP client implementation**: Use an existing MCP Python client library (e.g., `mcp` package) or implement minimal JSON-RPC?
- **LLM-as-judge**: For Q&A tool evaluation in L2, which judge model? GPT-4o is common but adds cost/dependency.
- **pass^k value of k**: tau-bench uses k=5, but each run costs money. Start with k=3?
- **Task refresh cadence**: How often to add new tasks to prevent overfitting?

---

## Results

Initial benchmark results (April 6, 2026) for three models — Qwen 3.6+ (free), GLM-5, and MiniMax M2.7 — across all three layers:

| Layer | Tasks | Qwen 3.6+ | GLM-5 | MiniMax M2.7 |
|-------|-------|-----------|-------|--------------|
| L1 Tool Selection | 46 | 80.4% | 78.3% | 78.3% |
| L2 Single-Tool Execution | 6 | 33.3%* | 66.7% | 66.7% |
| L3 Agentic Completion | 8 | 37.5% | 50.0% | 37.5% |

*Qwen L2 affected by 2 rate-limit failures on free tier.

Key findings:
- Debugging is universally the strongest category (100% for GLM-5 and MiniMax at L3).
- Feature addition is universally 0% at L3 across all models — the largest open gap for ARBuilder tooling.
- Tool selection clusters tightly (78–80%), making L1 a poor model differentiator at this stage.
- Streaming eliminated all mid-generation timeout failures after the first pre-streaming run.

Full methodology, per-category breakdowns, and analysis: [docs/benchmark-report.md](../../benchmark-report.md)
