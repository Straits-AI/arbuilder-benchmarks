# ARBuilder LLM Benchmark — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone benchmarking framework with a minimal agentic coding harness that evaluates LLMs on real Stylus development tasks across three layers: tool selection, single-tool execution, and multi-step agentic completion.

**Architecture:** Layered benchmark with a Python agent harness at center. The harness wraps an LLM (via OpenRouter), exposes tools (ARBuilder MCP + base file/bash tools), and runs an agent loop. Three evaluation layers score tool selection accuracy (L1), compilation/test success (L2), and end-to-end task completion with pass^k consistency (L3). Each task runs in a Docker container for reproducibility.

**Tech Stack:** Python 3.11+, httpx (HTTP client), PyYAML (task definitions), Docker SDK for Python, MCP Python SDK (mcp), pytest

---

## File Structure

```
ARBuilder-benchmarks/
├── pyproject.toml
├── README.md
├── .env.example
├── .gitignore
├── harness/
│   ├── __init__.py
│   ├── agent.py               # Core agent loop
│   ├── providers.py           # LLM provider (OpenRouter)
│   ├── trajectory.py          # Conversation/tool-call logging
│   ├── docker_env.py          # Docker-per-task environment
│   └── tools/
│       ├── __init__.py
│       ├── registry.py        # Unified tool registry
│       ├── base_tools.py      # bash, file_read, file_write, file_search
│       ├── mcp_client.py      # MCP client for ARBuilder
│       └── arbuilder_defs.py  # Static ARBuilder tool definitions (OpenAI format)
├── evaluation/
│   ├── __init__.py
│   ├── tool_match.py          # L1 evaluator
│   ├── execution.py           # L2 evaluator
│   ├── task_completion.py     # L3 evaluator
│   └── report.py              # Report generation
├── tasks/
│   ├── l1_tool_selection/     # L1 task YAML files
│   ├── l2_single_tool/        # L2 task directories
│   └── l3_agentic/            # L3 task directories
├── docker/
│   └── base/
│       └── Dockerfile         # Stylus dev base image
├── scripts/
│   ├── run_benchmark.py       # CLI entry point
│   └── create_task.py         # Task authoring helper
├── tests/
│   ├── conftest.py
│   ├── test_providers.py
│   ├── test_trajectory.py
│   ├── test_registry.py
│   ├── test_base_tools.py
│   ├── test_agent.py
│   ├── test_tool_match.py
│   ├── test_execution.py
│   ├── test_task_completion.py
│   └── test_docker_env.py
└── docs/
    └── superpowers/
        ├── specs/
        │   └── 2026-04-05-arbuilder-llm-benchmark-design.md
        └── plans/
            └── 2026-04-05-arbuilder-benchmark.md
```

---

## Milestone 1: Core Harness + L1 Tool Selection (April 6)

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `harness/__init__.py`
- Create: `harness/tools/__init__.py`
- Create: `evaluation/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Initialize git repo**

```bash
cd /Users/sohweimeng/Documents/projects/ARBuilder-benchmarks
git init
```

- [ ] **Step 2: Create pyproject.toml**

```toml
[project]
name = "arbuilder-benchmarks"
version = "0.1.0"
description = "LLM benchmarking framework for ARBuilder Stylus development"
requires-python = ">=3.11"
dependencies = [
    "httpx>=0.27",
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
]

[project.optional-dependencies]
docker = ["docker>=7.0"]
mcp = ["mcp>=1.0"]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 3: Create .env.example**

```
OPENROUTER_API_KEY=your-api-key-here
```

- [ ] **Step 4: Create .gitignore**

```gitignore
__pycache__/
*.pyc
.env
.venv/
*.egg-info/
dist/
results/
trajectories/
.pytest_cache/
```

- [ ] **Step 5: Create package init files**

Create empty `__init__.py` files for: `harness/`, `harness/tools/`, `evaluation/`, `tests/`.

- [ ] **Step 6: Create tests/conftest.py**

```python
import os
import pytest


@pytest.fixture
def api_key():
    """Return API key from env, skip if not set."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        pytest.skip("OPENROUTER_API_KEY not set")
    return key
```

- [ ] **Step 7: Install dependencies and verify**

```bash
cd /Users/sohweimeng/Documents/projects/ARBuilder-benchmarks
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v
```

Expected: 0 tests collected, no errors.

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .env.example .gitignore harness/ evaluation/ tests/
git commit -m "feat: project scaffolding with pyproject.toml and package structure"
```

---

### Task 2: LLM Provider

**Files:**
- Create: `harness/providers.py`
- Create: `tests/test_providers.py`

- [ ] **Step 1: Write failing tests for LLMProvider**

```python
# tests/test_providers.py
import json
import pytest
from unittest.mock import patch, MagicMock
from harness.providers import LLMProvider, LLMResponse


class TestLLMResponse:
    def test_parse_text_response(self):
        raw = {
            "choices": [{"message": {"content": "Hello", "tool_calls": None}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        resp = LLMResponse.from_api_response(raw)
        assert resp.content == "Hello"
        assert resp.tool_calls == []
        assert resp.is_done is True
        assert resp.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    def test_parse_tool_call_response(self):
        raw = {
            "choices": [{
                "message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "tc_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
        resp = LLMResponse.from_api_response(raw)
        assert resp.content is None
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0]["name"] == "bash"
        assert resp.tool_calls[0]["args"] == {"command": "ls"}
        assert resp.tool_calls[0]["id"] == "tc_1"
        assert resp.is_done is False

    def test_has_tool_calls(self):
        resp = LLMResponse(content=None, tool_calls=[{"name": "bash", "args": {}, "id": "1"}], usage={}, raw={})
        assert resp.has_tool_calls is True

        resp2 = LLMResponse(content="done", tool_calls=[], usage={}, raw={})
        assert resp2.has_tool_calls is False


class TestLLMProvider:
    def test_init_requires_api_key(self):
        with pytest.raises(ValueError, match="api_key"):
            LLMProvider(model="test/model", api_key="")

    def test_init_stores_config(self):
        provider = LLMProvider(model="anthropic/claude-sonnet-4", api_key="sk-test")
        assert provider.model == "anthropic/claude-sonnet-4"

    @patch("harness.providers.httpx.Client")
    def test_chat_sends_correct_payload(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "result", "tool_calls": None}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        mock_client.post.return_value = mock_response

        provider = LLMProvider(model="test/model", api_key="sk-test")
        messages = [{"role": "user", "content": "hello"}]
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]

        resp = provider.chat(messages, tools=tools, temperature=0)

        call_args = mock_client.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["model"] == "test/model"
        assert payload["messages"] == messages
        assert payload["tools"] == tools
        assert payload["temperature"] == 0
        assert resp.content == "result"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_providers.py -v
```

Expected: ImportError — `harness.providers` does not exist yet.

- [ ] **Step 3: Implement LLMProvider**

```python
# harness/providers.py
"""LLM provider wrapping OpenRouter's OpenAI-compatible API."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Parsed LLM API response."""

    content: str | None
    tool_calls: list[dict]  # [{"name": str, "args": dict, "id": str}]
    usage: dict
    raw: dict

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def is_done(self) -> bool:
        return not self.has_tool_calls and self.content is not None

    @classmethod
    def from_api_response(cls, data: dict) -> LLMResponse:
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
        raw_tool_calls = message.get("tool_calls") or []

        tool_calls = []
        for tc in raw_tool_calls:
            func = tc["function"]
            args = func.get("arguments", "{}")
            if isinstance(args, str):
                args = json.loads(args)
            tool_calls.append({
                "name": func["name"],
                "args": args,
                "id": tc["id"],
            })

        return cls(
            content=content,
            tool_calls=tool_calls,
            usage=data.get("usage", {}),
            raw=data,
        )


class LLMProvider:
    """OpenRouter-compatible LLM provider."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        max_retries: int = 3,
    ):
        if not api_key:
            raise ValueError("api_key is required")
        self.model = model
        self.api_key = api_key
        self.max_retries = max_retries
        self.client = httpx.Client(
            base_url=base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=120.0,
        )

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Send a chat completion request and return parsed response."""
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools

        for attempt in range(self.max_retries):
            try:
                response = self.client.post("/chat/completions", json=payload)

                if response.status_code in (400, 401, 403):
                    raise RuntimeError(
                        f"Non-retryable error {response.status_code}: {response.text[:200]}"
                    )

                if response.status_code == 429 or response.status_code >= 500:
                    logger.warning(
                        "HTTP %d (attempt %d/%d), retrying...",
                        response.status_code,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(min(2**attempt, 8))
                    continue

                response.raise_for_status()
                return LLMResponse.from_api_response(response.json())

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                logger.warning(
                    "Network error (attempt %d/%d): %s",
                    attempt + 1,
                    self.max_retries,
                    e,
                )
                time.sleep(min(2**attempt, 8))

        raise RuntimeError(f"All {self.max_retries} attempts failed for model {self.model}")

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_providers.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/providers.py tests/test_providers.py
git commit -m "feat: LLM provider with OpenRouter-compatible API and retry logic"
```

---

### Task 3: Trajectory Logger

**Files:**
- Create: `harness/trajectory.py`
- Create: `tests/test_trajectory.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_trajectory.py
import json
import tempfile
from pathlib import Path

from harness.trajectory import Trajectory


class TestTrajectory:
    def test_init(self):
        t = Trajectory(task_id="test-001", model="test/model", mode="with_arbuilder")
        assert t.task_id == "test-001"
        assert t.model == "test/model"
        assert t.turns == []

    def test_log_assistant_turn(self):
        t = Trajectory(task_id="test-001", model="test/model", mode="with_arbuilder")
        t.log_assistant(
            content="thinking...",
            tool_calls=[{"name": "bash", "args": {"command": "ls"}, "id": "tc_1"}],
            tokens={"prompt_tokens": 100, "completion_tokens": 50},
        )
        assert len(t.turns) == 1
        assert t.turns[0]["role"] == "assistant"
        assert t.turns[0]["tool_calls"][0]["name"] == "bash"

    def test_log_tool_result(self):
        t = Trajectory(task_id="test-001", model="test/model", mode="with_arbuilder")
        t.log_tool_result(tool_call_id="tc_1", content="file1.rs\nfile2.rs", latency_ms=150)
        assert len(t.turns) == 1
        assert t.turns[0]["role"] == "tool"
        assert t.turns[0]["latency_ms"] == 150

    def test_save_and_load(self):
        t = Trajectory(task_id="test-001", model="test/model", mode="with_arbuilder")
        t.log_assistant(content="hello", tool_calls=[], tokens={})
        t.finalize(outcome="completed")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "traj.json"
            t.save(path)
            data = json.loads(path.read_text())
            assert data["task_id"] == "test-001"
            assert data["outcome"] == "completed"
            assert len(data["turns"]) == 1

    def test_total_tokens(self):
        t = Trajectory(task_id="test-001", model="test/model", mode="with_arbuilder")
        t.log_assistant(content="a", tool_calls=[], tokens={"total_tokens": 100})
        t.log_assistant(content="b", tool_calls=[], tokens={"total_tokens": 200})
        assert t.total_tokens == 300
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_trajectory.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement Trajectory**

```python
# harness/trajectory.py
"""Trajectory logger — records every message, tool call, and result."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Trajectory:
    """Records the full conversation trajectory for a benchmark run."""

    task_id: str
    model: str
    mode: str  # "with_arbuilder" or "without_arbuilder"
    turns: list[dict] = field(default_factory=list)
    outcome: str = "incomplete"
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None

    def log_assistant(
        self,
        content: str | None,
        tool_calls: list[dict],
        tokens: dict,
    ) -> None:
        self.turns.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
            "tokens": tokens,
            "timestamp": time.time(),
        })

    def log_tool_result(
        self,
        tool_call_id: str,
        content: str,
        latency_ms: float,
    ) -> None:
        self.turns.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
            "latency_ms": latency_ms,
            "timestamp": time.time(),
        })

    def finalize(self, outcome: str) -> None:
        self.outcome = outcome
        self.end_time = time.time()

    @property
    def total_tokens(self) -> int:
        return sum(
            turn.get("tokens", {}).get("total_tokens", 0)
            for turn in self.turns
            if turn["role"] == "assistant"
        )

    @property
    def total_latency_ms(self) -> float:
        if self.end_time and self.start_time:
            return (self.end_time - self.start_time) * 1000
        return 0

    @property
    def num_turns(self) -> int:
        return sum(1 for t in self.turns if t["role"] == "assistant")

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "mode": self.mode,
            "turns": self.turns,
            "total_tokens": self.total_tokens,
            "total_latency_ms": self.total_latency_ms,
            "num_turns": self.num_turns,
            "outcome": self.outcome,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_trajectory.py -v
```

Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/trajectory.py tests/test_trajectory.py
git commit -m "feat: trajectory logger for recording agent conversations"
```

---

### Task 4: Tool Registry and ARBuilder Tool Definitions

**Files:**
- Create: `harness/tools/registry.py`
- Create: `harness/tools/arbuilder_defs.py`
- Create: `tests/test_registry.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_registry.py
from harness.tools.registry import ToolRegistry


class TestToolRegistry:
    def test_register_and_list(self):
        registry = ToolRegistry()

        def mock_handler(command: str) -> str:
            return f"ran: {command}"

        schema = {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
        registry.register("bash", schema, mock_handler)

        definitions = registry.get_definitions()
        assert len(definitions) == 1
        assert definitions[0]["function"]["name"] == "bash"

    def test_execute_calls_handler(self):
        registry = ToolRegistry()

        def mock_handler(**kwargs) -> str:
            return f"result: {kwargs['command']}"

        schema = {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
        registry.register("bash", schema, mock_handler)
        result = registry.execute("bash", {"command": "ls"})
        assert result == "result: ls"

    def test_execute_unknown_tool_raises(self):
        registry = ToolRegistry()
        try:
            registry.execute("nonexistent", {})
            assert False, "Should have raised"
        except KeyError:
            pass

    def test_get_tool_names(self):
        registry = ToolRegistry()
        schema = {
            "type": "function",
            "function": {"name": "test_tool", "description": "test", "parameters": {}},
        }
        registry.register("test_tool", schema, lambda: None)
        assert "test_tool" in registry.get_tool_names()


class TestARBuilderDefs:
    def test_definitions_load(self):
        from harness.tools.arbuilder_defs import ARBUILDER_TOOL_DEFINITIONS
        assert len(ARBUILDER_TOOL_DEFINITIONS) == 19

    def test_all_have_required_fields(self):
        from harness.tools.arbuilder_defs import ARBUILDER_TOOL_DEFINITIONS
        for defn in ARBUILDER_TOOL_DEFINITIONS:
            assert defn["type"] == "function"
            func = defn["function"]
            assert "name" in func
            assert "description" in func
            assert "parameters" in func

    def test_known_tools_present(self):
        from harness.tools.arbuilder_defs import ARBUILDER_TOOL_DEFINITIONS
        names = {d["function"]["name"] for d in ARBUILDER_TOOL_DEFINITIONS}
        assert "get_stylus_context" in names
        assert "generate_stylus_code" in names
        assert "ask_stylus" in names
        assert "generate_bridge_code" in names
        assert "orchestrate_dapp" in names
        assert "orchestrate_orbit" in names
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_registry.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement ToolRegistry**

```python
# harness/tools/registry.py
"""Unified tool registry — loads definitions, dispatches execution."""

from __future__ import annotations

from typing import Callable


class ToolRegistry:
    """Registry that maps tool names to schemas and handlers."""

    def __init__(self):
        self._tools: dict[str, dict] = {}  # name -> {"schema": ..., "handler": ...}

    def register(self, name: str, schema: dict, handler: Callable) -> None:
        self._tools[name] = {"schema": schema, "handler": handler}

    def get_definitions(self) -> list[dict]:
        return [tool["schema"] for tool in self._tools.values()]

    def get_tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, name: str, args: dict) -> str:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        handler = self._tools[name]["handler"]
        return handler(**args)
```

- [ ] **Step 4: Implement ARBuilder tool definitions**

Create `harness/tools/arbuilder_defs.py` containing all 19 ARBuilder MCP tool definitions in OpenAI function-calling format. This is a static file — the schemas are extracted from ARBuilder's `server.py TOOL_DEFINITIONS`.

```python
# harness/tools/arbuilder_defs.py
"""Static ARBuilder MCP tool definitions in OpenAI function-calling format.

These are the 19 tools exposed by ARBuilder's MCP server, converted to
OpenAI's tools format for use with any OpenAI-compatible API.

Source: ArbBuilder/src/mcp/server.py TOOL_DEFINITIONS (lines 52-853)
"""

ARBUILDER_TOOL_DEFINITIONS: list[dict] = [
    # M1: Stylus Tools (6)
    {
        "type": "function",
        "function": {
            "name": "get_stylus_context",
            "description": "Retrieve relevant Stylus documentation, code examples, and patterns using RAG-powered hybrid search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query for Stylus docs/code"},
                    "n_results": {"type": "integer", "description": "Number of results (1-20)", "default": 5},
                    "content_type": {"type": "string", "enum": ["all", "docs", "code"], "default": "all"},
                    "rerank": {"type": "boolean", "description": "Apply BM25 reranking", "default": True},
                    "target_version": {"type": "string", "description": "Target stylus-sdk version"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_stylus_code",
            "description": "Generate Stylus smart contract code from a natural language description.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of code to generate"},
                    "context_query": {"type": "string", "description": "Query to retrieve additional context"},
                    "contract_type": {"type": "string", "enum": ["erc20", "erc721", "erc1155", "custom"]},
                    "include_tests": {"type": "boolean", "default": False},
                    "temperature": {"type": "number", "default": 0.2},
                    "target_version": {"type": "string", "description": "Target stylus-sdk version"},
                    "cargo_toml": {"type": "string", "description": "Cargo.toml for SDK version detection"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_stylus",
            "description": "Ask questions about Stylus development, debugging, and concepts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question about Stylus"},
                    "code_context": {"type": "string", "description": "Code snippet for context"},
                    "question_type": {"type": "string", "enum": ["concept", "debugging", "comparison", "howto", "general"], "default": "general"},
                    "target_version": {"type": "string", "description": "Target stylus-sdk version"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_tests",
            "description": "Generate test cases for a Stylus smart contract.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contract_code": {"type": "string", "description": "Contract code to generate tests for"},
                    "test_framework": {"type": "string", "enum": ["rust_native", "foundry", "hardhat"], "default": "rust_native"},
                    "test_types": {"type": "array", "items": {"type": "string", "enum": ["unit", "integration", "fuzz"]}, "default": ["unit"]},
                    "coverage_focus": {"type": "array", "items": {"type": "string"}, "description": "Functions to focus on"},
                },
                "required": ["contract_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_workflow",
            "description": "Get Stylus build, deploy, test, or CLI reference workflows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "workflow_type": {"type": "string", "enum": ["build", "deploy", "test", "cli_reference", "networks", "all"]},
                    "network": {"type": "string", "enum": ["arbitrum_sepolia", "arbitrum_one", "arbitrum_nova", "local"], "default": "arbitrum_sepolia"},
                    "include_troubleshooting": {"type": "boolean", "default": True},
                },
                "required": ["workflow_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_stylus_code",
            "description": "Validate Stylus code by running cargo check in a Docker container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "lib.rs source code to validate"},
                    "cargo_toml": {"type": "string", "description": "Cargo.toml content (uses default if omitted)"},
                },
                "required": ["code"],
            },
        },
    },
    # M2: Arbitrum SDK Tools (3)
    {
        "type": "function",
        "function": {
            "name": "generate_bridge_code",
            "description": "Generate Arbitrum bridging code for ETH or ERC20 tokens.",
            "parameters": {
                "type": "object",
                "properties": {
                    "bridge_type": {"type": "string", "enum": ["eth_deposit", "eth_deposit_to", "eth_withdraw", "erc20_deposit", "erc20_withdraw", "eth_l1_l3", "erc20_l1_l3"]},
                    "amount": {"type": "string", "default": "0.1"},
                    "token_address": {"type": "string", "description": "L1 token address (for ERC20)"},
                    "destination_address": {"type": "string", "description": "Destination address"},
                },
                "required": ["bridge_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_messaging_code",
            "description": "Generate cross-chain messaging code via retryable tickets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_type": {"type": "string", "enum": ["l1_to_l2", "l2_to_l1", "l2_to_l1_claim", "check_status"]},
                    "include_example": {"type": "boolean", "default": True},
                },
                "required": ["message_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_bridging",
            "description": "Ask questions about Arbitrum bridging and cross-chain messaging.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question about bridging"},
                    "include_code_example": {"type": "boolean", "default": False},
                },
                "required": ["question"],
            },
        },
    },
    # M3: Full dApp Builder Tools (5)
    {
        "type": "function",
        "function": {
            "name": "generate_backend",
            "description": "Generate NestJS or Express backend with Arbitrum/Stylus integration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of backend functionality"},
                    "framework": {"type": "string", "enum": ["nestjs", "express"], "default": "nestjs"},
                    "template": {"type": "string", "enum": ["nestjs_stylus", "express_stylus", "nestjs_graphql", "api_gateway"]},
                    "contract_abi": {"type": "string", "description": "Contract ABI JSON"},
                    "contract_address": {"type": "string"},
                    "include_tests": {"type": "boolean", "default": False},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_frontend",
            "description": "Generate Next.js + wagmi + RainbowKit frontend for Arbitrum dApps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of frontend functionality"},
                    "template": {"type": "string", "enum": ["nextjs_wagmi", "daisyui_components", "contract_dashboard", "token_interface"]},
                    "contract_abi": {"type": "string", "description": "Contract ABI JSON"},
                    "contract_address": {"type": "string"},
                    "ui_framework": {"type": "string", "enum": ["tailwind", "daisyui"], "default": "daisyui"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_indexer",
            "description": "Generate The Graph subgraph for indexing Arbitrum contract events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of indexing requirements"},
                    "template": {"type": "string", "enum": ["erc20", "erc721", "defi", "custom"]},
                    "contract_address": {"type": "string"},
                    "contract_abi": {"type": "string"},
                    "start_block": {"type": "integer", "default": 0},
                    "network": {"type": "string", "enum": ["arbitrum-one", "arbitrum-sepolia"], "default": "arbitrum-sepolia"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_oracle",
            "description": "Generate Chainlink oracle integration for Arbitrum.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of oracle functionality"},
                    "oracle_type": {"type": "string", "enum": ["price_feed", "vrf", "automation", "functions"]},
                    "network": {"type": "string", "enum": ["arbitrum", "arbitrumSepolia"], "default": "arbitrumSepolia"},
                    "include_stylus": {"type": "boolean", "default": False},
                    "include_frontend": {"type": "boolean", "default": True},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "orchestrate_dapp",
            "description": "Orchestrate full dApp generation with contract, backend, frontend, indexer, and oracle.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of the dApp"},
                    "components": {"type": "array", "items": {"type": "string", "enum": ["contract", "backend", "frontend", "indexer", "oracle"]}, "default": ["contract", "backend", "frontend"]},
                    "network": {"type": "string", "enum": ["arbitrum", "arbitrumSepolia"], "default": "arbitrumSepolia"},
                    "backend_framework": {"type": "string", "enum": ["nestjs", "express"], "default": "nestjs"},
                    "contract_type": {"type": "string", "enum": ["counter", "token", "nft", "defi", "custom"], "default": "custom"},
                    "include_tests": {"type": "boolean", "default": False},
                },
                "required": ["prompt"],
            },
        },
    },
    # M4: Orbit Chain Tools (5)
    {
        "type": "function",
        "function": {
            "name": "generate_orbit_config",
            "description": "Generate Orbit chain configuration using @arbitrum/orbit-sdk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of configuration needed"},
                    "chain_id": {"type": "integer", "default": 412346},
                    "owner": {"type": "string", "description": "Chain owner address"},
                    "is_anytrust": {"type": "boolean", "default": False},
                    "native_token": {"type": "string", "description": "Custom gas token address"},
                    "parent_chain": {"type": "string", "enum": ["arbitrum-one", "arbitrum-sepolia", "ethereum-mainnet", "ethereum-sepolia"], "default": "arbitrum-sepolia"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_orbit_deployment",
            "description": "Generate Orbit chain rollup or token bridge deployment scripts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of deployment requirements"},
                    "deployment_type": {"type": "string", "enum": ["rollup", "token_bridge", "full"], "default": "rollup"},
                    "validators": {"type": "array", "items": {"type": "string"}},
                    "batch_posters": {"type": "array", "items": {"type": "string"}},
                    "native_token": {"type": "string"},
                    "parent_chain": {"type": "string", "enum": ["arbitrum-one", "arbitrum-sepolia", "ethereum-mainnet", "ethereum-sepolia"], "default": "arbitrum-sepolia"},
                    "rollup_version": {"type": "string", "enum": ["v2.1", "v3.1"], "default": "v3.1"},
                    "chain_id": {"type": "integer", "default": 412346},
                    "is_anytrust": {"type": "boolean", "default": False},
                    "rollup_address": {"type": "string", "description": "Existing rollup address for token_bridge"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_validator_setup",
            "description": "Generate validator, batch poster, or AnyTrust keyset management scripts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of validator management action"},
                    "action": {"type": "string", "enum": ["list", "add", "remove"], "default": "list"},
                    "target": {"type": "string", "enum": ["validator", "batch_poster", "keyset"], "default": "validator"},
                    "addresses": {"type": "array", "items": {"type": "string"}},
                    "rollup_address": {"type": "string"},
                    "sequencer_inbox": {"type": "string"},
                    "parent_chain": {"type": "string", "enum": ["arbitrum-one", "arbitrum-sepolia", "ethereum-mainnet", "ethereum-sepolia"], "default": "arbitrum-sepolia"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_orbit",
            "description": "Ask questions about Orbit chain deployment, configuration, and management.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question about Orbit chains"},
                    "question_type": {"type": "string", "enum": ["general", "deployment", "config", "validator", "troubleshooting"], "default": "general"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "orchestrate_orbit",
            "description": "Orchestrate full Orbit chain project scaffolding.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Description of the Orbit chain project"},
                    "chain_name": {"type": "string", "default": "my-orbit-chain"},
                    "chain_id": {"type": "integer", "default": 412346},
                    "is_anytrust": {"type": "boolean", "default": False},
                    "native_token": {"type": "string"},
                    "parent_chain": {"type": "string", "enum": ["arbitrum-one", "arbitrum-sepolia", "ethereum-mainnet", "ethereum-sepolia"], "default": "arbitrum-sepolia"},
                    "validators": {"type": "array", "items": {"type": "string"}},
                    "batch_posters": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["prompt"],
            },
        },
    },
]
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest tests/test_registry.py -v
```

Expected: All PASS.

- [ ] **Step 6: Commit**

```bash
git add harness/tools/registry.py harness/tools/arbuilder_defs.py tests/test_registry.py
git commit -m "feat: tool registry and all 19 ARBuilder tool definitions in OpenAI format"
```

---

### Task 5: Agent Loop

**Files:**
- Create: `harness/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agent.py
from unittest.mock import MagicMock
from harness.agent import AgentHarness
from harness.providers import LLMResponse
from harness.tools.registry import ToolRegistry


class TestAgentHarness:
    def _make_provider(self, responses: list[LLMResponse]) -> MagicMock:
        provider = MagicMock()
        provider.chat = MagicMock(side_effect=responses)
        provider.model = "test/model"
        return provider

    def _make_registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        schema = {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
        registry.register("bash", schema, lambda command: f"output: {command}")
        return registry

    def test_simple_text_response(self):
        """Agent gets a text response with no tool calls — done in 1 turn."""
        provider = self._make_provider([
            LLMResponse(content="The answer is 42", tool_calls=[], usage={"total_tokens": 50}, raw={}),
        ])
        harness = AgentHarness(provider=provider, registry=self._make_registry(), max_turns=5)
        trajectory = harness.run(task_id="test", prompt="What is 6*7?", mode="with_arbuilder")
        assert trajectory.outcome == "completed"
        assert trajectory.num_turns == 1

    def test_tool_call_then_response(self):
        """Agent calls a tool, gets result, then responds."""
        provider = self._make_provider([
            LLMResponse(
                content=None,
                tool_calls=[{"name": "bash", "args": {"command": "ls"}, "id": "tc_1"}],
                usage={"total_tokens": 30},
                raw={},
            ),
            LLMResponse(content="Found the files", tool_calls=[], usage={"total_tokens": 40}, raw={}),
        ])
        harness = AgentHarness(provider=provider, registry=self._make_registry(), max_turns=5)
        trajectory = harness.run(task_id="test", prompt="List files", mode="with_arbuilder")
        assert trajectory.outcome == "completed"
        assert trajectory.num_turns == 2

    def test_max_turns_exceeded(self):
        """Agent loops until max_turns is hit."""
        tool_response = LLMResponse(
            content=None,
            tool_calls=[{"name": "bash", "args": {"command": "ls"}, "id": "tc_1"}],
            usage={"total_tokens": 10},
            raw={},
        )
        provider = self._make_provider([tool_response] * 5)
        harness = AgentHarness(provider=provider, registry=self._make_registry(), max_turns=3)
        trajectory = harness.run(task_id="test", prompt="Loop forever", mode="with_arbuilder")
        assert trajectory.outcome == "max_turns"
        assert trajectory.num_turns == 3

    def test_tool_error_is_fed_back(self):
        """If tool execution fails, error is fed back to LLM."""
        registry = ToolRegistry()
        schema = {
            "type": "function",
            "function": {
                "name": "bad_tool",
                "description": "Always fails",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }

        def fail_handler(**kwargs):
            raise RuntimeError("tool crashed")

        registry.register("bad_tool", schema, fail_handler)

        provider = self._make_provider([
            LLMResponse(
                content=None,
                tool_calls=[{"name": "bad_tool", "args": {}, "id": "tc_1"}],
                usage={"total_tokens": 10},
                raw={},
            ),
            LLMResponse(content="I see the error", tool_calls=[], usage={"total_tokens": 20}, raw={}),
        ])
        harness = AgentHarness(provider=provider, registry=registry, max_turns=5)
        trajectory = harness.run(task_id="test", prompt="Do something", mode="with_arbuilder")
        assert trajectory.outcome == "completed"
        # Check that the error was fed back as a tool result
        tool_turns = [t for t in trajectory.turns if t["role"] == "tool"]
        assert any("tool crashed" in t["content"] for t in tool_turns)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_agent.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement AgentHarness**

```python
# harness/agent.py
"""Core agent loop — the minimal agentic coding harness."""

from __future__ import annotations

import logging
import time

from harness.providers import LLMProvider, LLMResponse
from harness.tools.registry import ToolRegistry
from harness.trajectory import Trajectory

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a coding agent with access to tools. Use the provided tools to complete the task.
When you are done, respond with your final answer in text (no tool call).
If a tool call fails, analyze the error and try a different approach."""


class AgentHarness:
    """Minimal agentic coding harness."""

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        max_turns: int = 15,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.provider = provider
        self.registry = registry
        self.max_turns = max_turns
        self.system_prompt = system_prompt

    def run(
        self,
        task_id: str,
        prompt: str,
        mode: str,
        temperature: float = 0,
    ) -> Trajectory:
        trajectory = Trajectory(
            task_id=task_id,
            model=getattr(self.provider, "model", "unknown"),
            mode=mode,
        )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        tool_definitions = self.registry.get_definitions()

        turns_used = 0
        while turns_used < self.max_turns:
            response = self.provider.chat(
                messages,
                tools=tool_definitions if tool_definitions else None,
                temperature=temperature,
            )

            trajectory.log_assistant(
                content=response.content,
                tool_calls=response.tool_calls,
                tokens=response.usage,
            )
            turns_used += 1

            if response.has_tool_calls:
                # Build assistant message for conversation history
                assistant_msg = {"role": "assistant", "content": response.content}
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": str(tc["args"])},
                    }
                    for tc in response.tool_calls
                ]
                messages.append(assistant_msg)

                # Execute each tool call
                for tc in response.tool_calls:
                    start = time.time()
                    try:
                        result = self.registry.execute(tc["name"], tc["args"])
                    except Exception as e:
                        result = f"Error: {e}"
                    latency_ms = (time.time() - start) * 1000

                    trajectory.log_tool_result(
                        tool_call_id=tc["id"],
                        content=str(result),
                        latency_ms=latency_ms,
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": str(result),
                    })
            else:
                # No tool calls — agent is done
                messages.append({"role": "assistant", "content": response.content})
                trajectory.finalize(outcome="completed")
                return trajectory

        trajectory.finalize(outcome="max_turns")
        return trajectory
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_agent.py -v
```

Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/agent.py tests/test_agent.py
git commit -m "feat: core agent loop with tool execution and trajectory recording"
```

---

### Task 6: L1 Evaluator

**Files:**
- Create: `evaluation/tool_match.py`
- Create: `tests/test_tool_match.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_tool_match.py
from evaluation.tool_match import evaluate_tool_selection, L1Result


class TestToolMatch:
    def test_exact_match_single_tool(self):
        expected = [{"name": "ask_stylus", "required_args": ["question"]}]
        actual_calls = [{"name": "ask_stylus", "args": {"question": "How do mappings work?"}, "id": "1"}]
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.tool_name_accuracy == 1.0
        assert result.arg_completeness == 1.0
        assert result.passed is True

    def test_wrong_tool(self):
        expected = [{"name": "ask_stylus", "required_args": ["question"]}]
        actual_calls = [{"name": "generate_stylus_code", "args": {"prompt": "something"}, "id": "1"}]
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.tool_name_accuracy == 0.0
        assert result.passed is False

    def test_missing_required_arg(self):
        expected = [{"name": "generate_bridge_code", "required_args": ["bridge_type"]}]
        actual_calls = [{"name": "generate_bridge_code", "args": {"amount": "0.5"}, "id": "1"}]
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.tool_name_accuracy == 1.0
        assert result.arg_completeness == 0.0
        assert result.passed is False

    def test_multi_tool_precision_recall(self):
        expected = [
            {"name": "ask_stylus", "required_args": ["question"]},
            {"name": "validate_stylus_code", "required_args": ["code"]},
        ]
        # Agent called ask_stylus but not validate
        actual_calls = [{"name": "ask_stylus", "args": {"question": "help"}, "id": "1"}]
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.tool_name_accuracy == 0.5  # recall: 1 of 2 expected
        assert result.precision == 1.0  # all called tools were correct
        assert result.recall == 0.5

    def test_false_call(self):
        expected = []  # no tool should be called
        actual_calls = [{"name": "bash", "args": {"command": "ls"}, "id": "1"}]
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.false_call is True
        assert result.passed is False

    def test_no_call_when_expected_none(self):
        expected = []
        actual_calls = []
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.false_call is False
        assert result.passed is True

    def test_extra_tools_penalize_precision(self):
        expected = [{"name": "ask_stylus", "required_args": ["question"]}]
        actual_calls = [
            {"name": "ask_stylus", "args": {"question": "help"}, "id": "1"},
            {"name": "get_stylus_context", "args": {"query": "mappings"}, "id": "2"},
        ]
        result = evaluate_tool_selection(expected, actual_calls)
        assert result.recall == 1.0
        assert result.precision == 0.5  # 1 correct out of 2 called
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_tool_match.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement L1 evaluator**

```python
# evaluation/tool_match.py
"""L1 evaluator — tool selection accuracy via exact match and argument checking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class L1Result:
    """Result of evaluating a single L1 task."""

    task_id: str = ""
    tool_name_accuracy: float = 0.0  # recall of expected tools
    precision: float = 0.0
    recall: float = 0.0
    arg_completeness: float = 0.0
    false_call: bool = False
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "tool_name_accuracy": self.tool_name_accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "arg_completeness": self.arg_completeness,
            "false_call": self.false_call,
            "passed": self.passed,
        }


def evaluate_tool_selection(
    expected_tools: list[dict],
    actual_calls: list[dict],
) -> L1Result:
    """Evaluate tool selection against ground truth.

    Args:
        expected_tools: List of {"name": str, "required_args": [str]}
        actual_calls: List of {"name": str, "args": dict, "id": str}
    """
    expected_names = {t["name"] for t in expected_tools}
    actual_names = {c["name"] for c in actual_calls}

    # No tools expected
    if not expected_names:
        is_false_call = len(actual_names) > 0
        return L1Result(
            precision=0.0 if is_false_call else 1.0,
            recall=1.0,
            tool_name_accuracy=1.0 if not is_false_call else 0.0,
            arg_completeness=1.0 if not is_false_call else 0.0,
            false_call=is_false_call,
            passed=not is_false_call,
        )

    # Calculate precision and recall on tool names
    correct = expected_names & actual_names
    precision = len(correct) / len(actual_names) if actual_names else 0.0
    recall = len(correct) / len(expected_names)

    # Argument completeness — for each correctly-selected tool,
    # check if required args are present
    arg_scores = []
    for exp in expected_tools:
        if exp["name"] not in actual_names:
            arg_scores.append(0.0)
            continue
        # Find the matching actual call
        matching_call = next((c for c in actual_calls if c["name"] == exp["name"]), None)
        if not matching_call:
            arg_scores.append(0.0)
            continue
        required = exp.get("required_args", [])
        if not required:
            arg_scores.append(1.0)
            continue
        present = sum(1 for arg in required if arg in matching_call.get("args", {}))
        arg_scores.append(present / len(required))

    arg_completeness = sum(arg_scores) / len(arg_scores) if arg_scores else 1.0

    passed = recall == 1.0 and arg_completeness == 1.0

    return L1Result(
        tool_name_accuracy=recall,
        precision=precision,
        recall=recall,
        arg_completeness=arg_completeness,
        false_call=False,
        passed=passed,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_tool_match.py -v
```

Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add evaluation/tool_match.py tests/test_tool_match.py
git commit -m "feat: L1 evaluator with tool name matching, arg completeness, precision/recall"
```

---

### Task 7: Task Loader

**Files:**
- Create: `harness/task_loader.py`
- Create: `tests/test_task_loader.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_task_loader.py
import tempfile
from pathlib import Path

import yaml

from harness.task_loader import load_task, load_tasks_from_dir, BenchmarkTask


class TestTaskLoader:
    def _write_task(self, tmpdir: Path, task_data: dict) -> Path:
        path = tmpdir / "task.yaml"
        path.write_text(yaml.dump(task_data))
        return path

    def test_load_single_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_task(Path(tmpdir), {
                "id": "test-001",
                "layer": "l1_tool_selection",
                "category": "debugging",
                "difficulty": "easy",
                "prompt": "Fix the storage bug",
                "expected_tools": [
                    {"name": "ask_stylus", "required_args": ["question"]},
                ],
            })
            task = load_task(path)
            assert task.id == "test-001"
            assert task.layer == "l1_tool_selection"
            assert task.prompt == "Fix the storage bug"
            assert len(task.expected_tools) == 1

    def test_load_tasks_from_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            for i in range(3):
                d = base / f"task-{i:03d}"
                d.mkdir()
                (d / "task.yaml").write_text(yaml.dump({
                    "id": f"task-{i:03d}",
                    "layer": "l1_tool_selection",
                    "category": "debugging",
                    "difficulty": "easy",
                    "prompt": f"Task {i}",
                    "expected_tools": [],
                }))
            tasks = load_tasks_from_dir(base)
            assert len(tasks) == 3

    def test_task_has_validation_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_task(Path(tmpdir), {
                "id": "test-002",
                "layer": "l2_single_tool",
                "category": "creation",
                "difficulty": "medium",
                "prompt": "Create an ERC20",
                "expected_tools": [],
                "validation": {
                    "compilation": True,
                    "tests": {
                        "fail_to_pass": ["test_mint"],
                        "pass_to_pass": ["test_init"],
                    },
                },
            })
            task = load_task(path)
            assert task.validation["compilation"] is True
            assert task.validation["tests"]["fail_to_pass"] == ["test_mint"]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_task_loader.py -v
```

Expected: ImportError.

- [ ] **Step 3: Implement task loader**

```python
# harness/task_loader.py
"""Load benchmark task definitions from YAML files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class BenchmarkTask:
    """A single benchmark task."""

    id: str
    layer: str
    category: str
    difficulty: str
    prompt: str
    expected_tools: list[dict] = field(default_factory=list)
    validation: dict = field(default_factory=dict)
    docker_image: str = "arbuilder-bench/stylus-base:latest"
    setup_commands: list[str] = field(default_factory=list)
    workspace_dir: Path | None = None  # resolved at load time


def load_task(path: Path) -> BenchmarkTask:
    """Load a single task from a YAML file."""
    data = yaml.safe_load(path.read_text())
    task = BenchmarkTask(
        id=data["id"],
        layer=data["layer"],
        category=data["category"],
        difficulty=data["difficulty"],
        prompt=data["prompt"],
        expected_tools=data.get("expected_tools", []),
        validation=data.get("validation", {}),
        docker_image=data.get("docker_image", "arbuilder-bench/stylus-base:latest"),
        setup_commands=data.get("setup_commands", []),
    )
    # If there's a workspace/ directory next to the task.yaml, record it
    workspace = path.parent / "workspace"
    if workspace.is_dir():
        task.workspace_dir = workspace
    return task


def load_tasks_from_dir(directory: Path, layer: str | None = None) -> list[BenchmarkTask]:
    """Load all tasks from a directory tree.

    Searches recursively for task.yaml files.
    """
    tasks = []
    for task_file in sorted(directory.rglob("task.yaml")):
        task = load_task(task_file)
        if layer and task.layer != layer:
            continue
        tasks.append(task)
    return tasks
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_task_loader.py -v
```

Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/task_loader.py tests/test_task_loader.py
git commit -m "feat: YAML-based task loader with BenchmarkTask dataclass"
```

---

### Task 8: L1 Task Data — Prompts with Ground Truth

**Files:**
- Create: `tasks/l1_tool_selection/` — ~40 task YAML files across 7 categories

This is the data design task. Each task is a single YAML file with a prompt and expected tool(s).

- [ ] **Step 1: Create category directories**

```bash
mkdir -p tasks/l1_tool_selection/{debugging,creation,feature-addition,testing,dapp,bridging,orbit}
```

- [ ] **Step 2: Create debugging tasks (8 tasks)**

Create `tasks/l1_tool_selection/debugging/task.yaml` files. Example of one:

```yaml
# tasks/l1_tool_selection/debugging/debug-storage-001/task.yaml
id: "debug-storage-001"
layer: "l1_tool_selection"
category: "debugging"
difficulty: "easy"
prompt: |
  My Stylus contract has a storage mapping `mapping(address => uint256) balances`.
  When I call `deposit()` and then `get_balance()`, it always returns 0.
  Here's my code:

  ```rust
  #[public]
  impl MyContract {
      pub fn deposit(&mut self) {
          let sender = self.vm().msg_sender();
          let value = self.vm().msg_value();
          self.balances.setter(sender).set(value);
      }
      pub fn get_balance(&self, addr: Address) -> U256 {
          self.balances.get(addr)
      }
  }
  ```

  What's wrong and how do I fix it?
expected_tools:
  - name: "ask_stylus"
    required_args: ["question"]
```

Create all 8 debugging tasks covering: storage bugs, borrow checker errors, SDK 0.9-to-0.10 migration, event emission issues, cross-contract call failures, import errors, `no_std` issues, and ABI export errors. Each with realistic code snippets.

- [ ] **Step 3: Create contract creation tasks (8 tasks)**

Cover: basic ERC20, ERC721 NFT, voting contract, staking contract, multisig wallet, escrow, counter, and token vesting. Each prompt describes the contract requirements in natural language.

```yaml
# tasks/l1_tool_selection/creation/erc20-001/task.yaml
id: "create-erc20-001"
layer: "l1_tool_selection"
category: "creation"
difficulty: "easy"
prompt: |
  Generate a Stylus smart contract for an ERC20 token called "BenchToken" (symbol: BNCH)
  with 18 decimals. It should support:
  - mint (owner only)
  - burn
  - transfer
  - approve/transferFrom
  Use stylus-sdk 0.10.0.
expected_tools:
  - name: "generate_stylus_code"
    required_args: ["prompt"]
```

- [ ] **Step 4: Create feature addition tasks (6 tasks)**

Cover: add access control to existing contract, add event emission, add oracle price feed, add pausable functionality, add new getter function, add cross-contract call.

```yaml
# tasks/l1_tool_selection/feature-addition/add-access-control-001/task.yaml
id: "feature-access-control-001"
layer: "l1_tool_selection"
category: "feature-addition"
difficulty: "medium"
prompt: |
  I have an existing Stylus ERC20 contract. I need to add role-based access control
  so that only addresses with the MINTER_ROLE can call the mint function.
  The contract currently has no access control. How should I implement this?

  Here's my current contract:
  ```rust
  sol_storage! {
      #[entrypoint]
      pub struct Token {
          mapping(address => uint256) balances;
          uint256 total_supply;
      }
  }

  #[public]
  impl Token {
      pub fn mint(&mut self, to: Address, amount: U256) {
          // currently anyone can call this
          let bal = self.balances.get(to);
          self.balances.setter(to).set(bal + amount);
          let supply = self.total_supply.get();
          self.total_supply.set(supply + amount);
      }
  }
  ```
expected_tools:
  - name: "ask_stylus"
    required_args: ["question"]
```

- [ ] **Step 5: Create testing tasks (4 tasks)**

Cover: unit tests for ERC20, edge case tests, fuzz test generation, integration test with mock.

```yaml
# tasks/l1_tool_selection/testing/gen-tests-erc20-001/task.yaml
id: "test-erc20-001"
layer: "l1_tool_selection"
category: "testing"
difficulty: "easy"
prompt: |
  Generate comprehensive unit tests for this Stylus ERC20 contract:

  ```rust
  sol_storage! {
      #[entrypoint]
      pub struct Token {
          mapping(address => uint256) balances;
          mapping(address => mapping(address => uint256)) allowances;
          uint256 total_supply;
      }
  }

  #[public]
  impl Token {
      pub fn balance_of(&self, owner: Address) -> U256 { self.balances.get(owner) }
      pub fn transfer(&mut self, to: Address, amount: U256) -> bool { /* ... */ }
      pub fn approve(&mut self, spender: Address, amount: U256) -> bool { /* ... */ }
      pub fn transfer_from(&mut self, from: Address, to: Address, amount: U256) -> bool { /* ... */ }
  }
  ```

  Test all public functions including edge cases like zero transfer and overflow.
expected_tools:
  - name: "generate_tests"
    required_args: ["contract_code"]
```

- [ ] **Step 6: Create dApp scaffolding tasks (4 tasks)**

Cover: full dApp with counter, token dashboard, NFT marketplace frontend, backend with contract integration.

```yaml
# tasks/l1_tool_selection/dapp/full-dapp-counter-001/task.yaml
id: "dapp-counter-001"
layer: "l1_tool_selection"
category: "dapp"
difficulty: "medium"
prompt: |
  I want to build a full dApp for a Stylus counter contract. I need:
  - The Stylus smart contract (increment, decrement, get_count)
  - A Next.js frontend with wagmi to interact with the contract
  - A NestJS backend API
  Deploy to Arbitrum Sepolia.
expected_tools:
  - name: "orchestrate_dapp"
    required_args: ["prompt"]
```

- [ ] **Step 7: Create bridging tasks (4 tasks)**

Cover: ETH deposit L1→L2, ERC20 bridge, cross-chain messaging, bridging Q&A.

```yaml
# tasks/l1_tool_selection/bridging/eth-bridge-001/task.yaml
id: "bridge-eth-001"
layer: "l1_tool_selection"
category: "bridging"
difficulty: "easy"
prompt: |
  I need to bridge 0.5 ETH from Ethereum mainnet to Arbitrum One.
  Generate the TypeScript code using the Arbitrum SDK.
expected_tools:
  - name: "generate_bridge_code"
    required_args: ["bridge_type"]
```

- [ ] **Step 8: Create orbit tasks (4 tasks)**

Cover: orbit config, deployment, validator setup, full orchestration.

```yaml
# tasks/l1_tool_selection/orbit/orbit-config-001/task.yaml
id: "orbit-config-001"
layer: "l1_tool_selection"
category: "orbit"
difficulty: "medium"
prompt: |
  Configure a new Orbit chain as an AnyTrust chain with a custom ERC20 gas token
  at address 0x1234...5678. The chain should be deployed on Arbitrum Sepolia
  with chain ID 98765.
expected_tools:
  - name: "generate_orbit_config"
    required_args: ["prompt"]
```

- [ ] **Step 9: Create "no tool needed" tasks (4 tasks)**

Tasks where the correct answer is to NOT call any tool — tests false call rate.

```yaml
# tasks/l1_tool_selection/debugging/no-tool-general-001/task.yaml
id: "no-tool-001"
layer: "l1_tool_selection"
category: "debugging"
difficulty: "easy"
prompt: |
  What is the difference between a Rollup and an AnyTrust chain in Arbitrum?
  Just explain the concept.
expected_tools: []
```

- [ ] **Step 10: Create multi-tool tasks (4 tasks)**

Tasks where multiple tools should be used.

```yaml
# tasks/l1_tool_selection/creation/multi-tool-001/task.yaml
id: "multi-tool-001"
layer: "l1_tool_selection"
category: "creation"
difficulty: "hard"
prompt: |
  Build a Stylus ERC20 token contract, validate that it compiles,
  and generate unit tests for it. Use stylus-sdk 0.10.0.
expected_tools:
  - name: "generate_stylus_code"
    required_args: ["prompt"]
  - name: "validate_stylus_code"
    required_args: ["code"]
  - name: "generate_tests"
    required_args: ["contract_code"]
```

- [ ] **Step 11: Verify all tasks load**

```bash
python -c "
from harness.task_loader import load_tasks_from_dir
from pathlib import Path
tasks = load_tasks_from_dir(Path('tasks/l1_tool_selection'))
print(f'Loaded {len(tasks)} L1 tasks')
for t in tasks:
    print(f'  {t.id}: {t.category} ({t.difficulty}) - expects {len(t.expected_tools)} tools')
"
```

Expected: ~42 tasks loaded, no errors.

- [ ] **Step 12: Commit**

```bash
git add tasks/l1_tool_selection/
git commit -m "feat: L1 task data — 42 tool selection tasks across 7 categories"
```

---

### Task 9: CLI Runner and L1 Report

**Files:**
- Create: `scripts/run_benchmark.py`
- Create: `evaluation/report.py`

- [ ] **Step 1: Implement report generator**

```python
# evaluation/report.py
"""Generate benchmark reports from evaluation results."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class L1Report:
    """Aggregated L1 evaluation report."""

    model: str
    results: list[dict] = field(default_factory=list)

    @property
    def overall_accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r["passed"]) / len(self.results)

    @property
    def by_category(self) -> dict[str, float]:
        cats: dict[str, list] = defaultdict(list)
        for r in self.results:
            cats[r.get("category", "unknown")].append(r["passed"])
        return {cat: sum(v) / len(v) for cat, v in cats.items()}

    @property
    def avg_precision(self) -> float:
        vals = [r["precision"] for r in self.results if r.get("precision") is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def avg_recall(self) -> float:
        vals = [r["recall"] for r in self.results if r.get("recall") is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def false_call_rate(self) -> float:
        no_tool_tasks = [r for r in self.results if r.get("expected_tools_count", 0) == 0]
        if not no_tool_tasks:
            return 0.0
        return sum(1 for r in no_tool_tasks if r["false_call"]) / len(no_tool_tasks)

    def to_text(self) -> str:
        lines = [
            f"Model: {self.model}",
            f"",
            f"L1 Tool Selection:",
            f"  Overall Accuracy: {self.overall_accuracy:.1%} ({sum(1 for r in self.results if r['passed'])}/{len(self.results)})",
            f"  Avg Precision: {self.avg_precision:.1%}",
            f"  Avg Recall: {self.avg_recall:.1%}",
            f"  False Call Rate: {self.false_call_rate:.1%}",
            f"  By Category:",
        ]
        for cat, acc in sorted(self.by_category.items()):
            lines.append(f"    {cat}: {acc:.1%}")
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "overall_accuracy": self.overall_accuracy,
            "avg_precision": self.avg_precision,
            "avg_recall": self.avg_recall,
            "false_call_rate": self.false_call_rate,
            "by_category": self.by_category,
            "results": self.results,
        }
        path.write_text(json.dumps(data, indent=2))
```

- [ ] **Step 2: Implement CLI runner**

```python
#!/usr/bin/env python3
# scripts/run_benchmark.py
"""CLI entry point for running benchmarks."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

load_dotenv()

from harness.providers import LLMProvider
from harness.tools.registry import ToolRegistry
from harness.tools.arbuilder_defs import ARBUILDER_TOOL_DEFINITIONS
from harness.agent import AgentHarness
from harness.task_loader import load_tasks_from_dir
from evaluation.tool_match import evaluate_tool_selection
from evaluation.report import L1Report


def run_l1(model: str, api_key: str, tasks_dir: Path, output_dir: Path) -> None:
    """Run L1 tool selection benchmark."""
    provider = LLMProvider(model=model, api_key=api_key)

    # For L1, we don't execute tools — we just check which tools the LLM selects.
    # We give it the tool definitions and a prompt, and check its first response.
    tool_defs = ARBUILDER_TOOL_DEFINITIONS

    tasks = load_tasks_from_dir(tasks_dir, layer="l1_tool_selection")
    if not tasks:
        print(f"No L1 tasks found in {tasks_dir}")
        return

    print(f"Running L1 benchmark: {len(tasks)} tasks with model {model}")
    print("-" * 60)

    report = L1Report(model=model)

    for i, task in enumerate(tasks):
        print(f"  [{i + 1}/{len(tasks)}] {task.id}...", end=" ", flush=True)

        try:
            response = provider.chat(
                messages=[
                    {"role": "system", "content": "You are a coding agent. Use the available tools to help with the task. If no tool is needed, respond in text."},
                    {"role": "user", "content": task.prompt},
                ],
                tools=tool_defs,
                temperature=0,
            )

            result = evaluate_tool_selection(
                expected_tools=task.expected_tools,
                actual_calls=response.tool_calls,
            )
            result.task_id = task.id

            result_dict = result.to_dict()
            result_dict["category"] = task.category
            result_dict["difficulty"] = task.difficulty
            result_dict["expected_tools_count"] = len(task.expected_tools)
            result_dict["actual_tools"] = [tc["name"] for tc in response.tool_calls]
            report.results.append(result_dict)

            status = "PASS" if result.passed else "FAIL"
            print(status)

        except Exception as e:
            print(f"ERROR: {e}")
            report.results.append({
                "task_id": task.id,
                "category": task.category,
                "difficulty": task.difficulty,
                "passed": False,
                "error": str(e),
                "tool_name_accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "arg_completeness": 0.0,
                "false_call": False,
                "expected_tools_count": len(task.expected_tools),
                "actual_tools": [],
            })

    print("-" * 60)
    print(report.to_text())

    report.save(output_dir / f"l1_{model.replace('/', '_')}.json")
    print(f"\nResults saved to {output_dir / f'l1_{model.replace(chr(47), chr(95))}.json'}")

    provider.close()


def main():
    parser = argparse.ArgumentParser(description="ARBuilder LLM Benchmark")
    parser.add_argument("--layer", choices=["l1", "l2", "l3"], required=True, help="Benchmark layer")
    parser.add_argument("--model", required=True, help="Model ID (e.g., anthropic/claude-sonnet-4)")
    parser.add_argument("--tasks-dir", default="tasks", help="Tasks directory")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    parser.add_argument("--api-key", default=None, help="OpenRouter API key (or set OPENROUTER_API_KEY)")

    args = parser.parse_args()
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY required (--api-key or env var)")
        sys.exit(1)

    tasks_dir = Path(args.tasks_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.layer == "l1":
        run_l1(args.model, api_key, tasks_dir, output_dir)
    elif args.layer == "l2":
        print("L2 benchmark not yet implemented (Milestone 2: April 10)")
        sys.exit(1)
    elif args.layer == "l3":
        print("L3 benchmark not yet implemented (Milestone 3: April 15)")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify CLI runs (dry-run without API key)**

```bash
python scripts/run_benchmark.py --layer l1 --model test/model --help
```

Expected: Help text printed, no errors.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_benchmark.py evaluation/report.py
git commit -m "feat: CLI runner for L1 benchmark and report generator"
```

- [ ] **Step 5: Update README.md**

Create `README.md` with project overview, setup instructions, and how to run L1.

```markdown
# ARBuilder LLM Benchmark

Benchmarking framework for evaluating LLMs on Stylus smart contract development tasks. Measures tool selection accuracy, code generation quality, and agentic task completion.

## Quick Start

### Setup
​```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # Add your OPENROUTER_API_KEY
​```

### Run L1: Tool Selection Benchmark
​```bash
python scripts/run_benchmark.py --layer l1 --model anthropic/claude-sonnet-4
​```

### Run Tests
​```bash
pytest tests/ -v
​```

## Architecture

Three-layer benchmark:
- **L1 — Tool Selection**: Does the LLM pick the right ARBuilder MCP tool for a given task?
- **L2 — Single-Tool Execution**: Does the tool output compile and pass tests? (April 10)
- **L3 — Agentic Task Completion**: Can the LLM complete a full multi-step workflow? (April 15)

Two modes:
- **With ARBuilder**: 19 MCP tools + bash + file ops
- **Without ARBuilder**: bash + file ops only (baseline)

See [design spec](docs/superpowers/specs/2026-04-05-arbuilder-llm-benchmark-design.md) for full details.
```

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: README with setup instructions and L1 usage"
```

---

## Milestone 2: Docker + L2 Single-Tool Execution (April 10)

### Task 10: Docker Base Image

**Files:**
- Create: `docker/base/Dockerfile`

- [ ] **Step 1: Create Dockerfile for Stylus dev environment**

```dockerfile
# docker/base/Dockerfile
FROM rust:1.91.0-slim-bookworm

# Install system deps
RUN apt-get update && apt-get install -y \
    pkg-config libssl-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

# Add wasm target
RUN rustup target add wasm32-unknown-unknown

# Pre-cache common Stylus dependencies by creating a dummy project
RUN cargo init /tmp/warmup && \
    cd /tmp/warmup && \
    echo '[dependencies]\nstylus-sdk = "0.10.0"\nalloy-primitives = "1.0.1"\nalloy-sol-types = "1.0.1"\n\n[lib]\ncrate-type = ["lib", "cdylib"]' > Cargo.toml && \
    echo '[toolchain]\nchannel = "1.91.0"\ntargets = ["wasm32-unknown-unknown"]' > rust-toolchain.toml && \
    echo '[workspace]\n[workspace.networks]\n[contract]' > Stylus.toml && \
    cargo check --target wasm32-unknown-unknown 2>/dev/null || true && \
    rm -rf /tmp/warmup

WORKDIR /workspace
```

- [ ] **Step 2: Build the image**

```bash
cd /Users/sohweimeng/Documents/projects/ARBuilder-benchmarks
docker build -t arbuilder-bench/stylus-base:latest docker/base/
```

- [ ] **Step 3: Verify the image works**

```bash
docker run --rm arbuilder-bench/stylus-base:latest rustc --version
# Expected: rustc 1.91.0
docker run --rm arbuilder-bench/stylus-base:latest rustup target list --installed | grep wasm
# Expected: wasm32-unknown-unknown
```

- [ ] **Step 4: Commit**

```bash
git add docker/base/Dockerfile
git commit -m "feat: Docker base image for Stylus compilation environment"
```

---

### Task 11: Docker Environment Manager

**Files:**
- Create: `harness/docker_env.py`
- Create: `tests/test_docker_env.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_docker_env.py
import pytest
from unittest.mock import MagicMock, patch
from harness.docker_env import DockerEnvironment


class TestDockerEnvironment:
    @patch("harness.docker_env.docker")
    def test_create_starts_container(self, mock_docker):
        mock_client = MagicMock()
        mock_docker.from_env.return_value = mock_client
        mock_container = MagicMock()
        mock_container.id = "abc123"
        mock_client.containers.run.return_value = mock_container

        env = DockerEnvironment(image="arbuilder-bench/stylus-base:latest")
        env.create()
        mock_client.containers.run.assert_called_once()
        assert env.container_id == "abc123"

    @patch("harness.docker_env.docker")
    def test_execute_runs_command(self, mock_docker):
        mock_client = MagicMock()
        mock_docker.from_env.return_value = mock_client
        mock_container = MagicMock()
        mock_container.id = "abc123"
        mock_container.exec_run.return_value = (0, b"hello world")
        mock_client.containers.run.return_value = mock_container
        mock_client.containers.get.return_value = mock_container

        env = DockerEnvironment(image="arbuilder-bench/stylus-base:latest")
        env.create()
        exit_code, output = env.execute("echo hello world")
        assert exit_code == 0
        assert "hello world" in output

    @patch("harness.docker_env.docker")
    def test_destroy_removes_container(self, mock_docker):
        mock_client = MagicMock()
        mock_docker.from_env.return_value = mock_client
        mock_container = MagicMock()
        mock_container.id = "abc123"
        mock_client.containers.run.return_value = mock_container
        mock_client.containers.get.return_value = mock_container

        env = DockerEnvironment(image="arbuilder-bench/stylus-base:latest")
        env.create()
        env.destroy()
        mock_container.remove.assert_called_once_with(force=True)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_docker_env.py -v
```

- [ ] **Step 3: Implement DockerEnvironment**

```python
# harness/docker_env.py
"""Docker-per-task environment management (SWE-bench style)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import docker

logger = logging.getLogger(__name__)


class DockerEnvironment:
    """Manages a Docker container for a single benchmark task."""

    def __init__(self, image: str = "arbuilder-bench/stylus-base:latest"):
        self.image = image
        self.client = docker.from_env()
        self.container = None
        self.container_id: str | None = None

    def create(self, workspace_dir: Path | None = None) -> None:
        """Start a fresh container from the base image."""
        self.container = self.client.containers.run(
            self.image,
            command="sleep infinity",
            detach=True,
            working_dir="/workspace",
        )
        self.container_id = self.container.id
        logger.info("Created container %s", self.container_id[:12])

        if workspace_dir and workspace_dir.is_dir():
            self._copy_to_container(workspace_dir, "/workspace")

    def execute(self, command: str, timeout: int = 120) -> tuple[int, str]:
        """Execute a command inside the container."""
        container = self.client.containers.get(self.container_id)
        exit_code, output = container.exec_run(
            ["bash", "-c", command],
            workdir="/workspace",
            demux=False,
        )
        return exit_code, output.decode("utf-8", errors="replace")

    def copy_file(self, local_path: Path, container_path: str) -> None:
        """Copy a file into the container."""
        import tarfile
        import io

        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            tar.add(str(local_path), arcname=Path(container_path).name)
        tar_stream.seek(0)

        container = self.client.containers.get(self.container_id)
        container.put_archive(str(Path(container_path).parent), tar_stream)

    def _copy_to_container(self, local_dir: Path, container_dir: str) -> None:
        """Copy a directory into the container."""
        import tarfile
        import io

        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            for f in local_dir.rglob("*"):
                if f.is_file():
                    arcname = str(f.relative_to(local_dir))
                    tar.add(str(f), arcname=arcname)
        tar_stream.seek(0)

        container = self.client.containers.get(self.container_id)
        container.put_archive(container_dir, tar_stream)

    def destroy(self) -> None:
        """Stop and remove the container."""
        if self.container_id:
            try:
                container = self.client.containers.get(self.container_id)
                container.remove(force=True)
                logger.info("Destroyed container %s", self.container_id[:12])
            except docker.errors.NotFound:
                pass
            self.container_id = None

    def __enter__(self):
        self.create()
        return self

    def __exit__(self, *args):
        self.destroy()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_docker_env.py -v
```

- [ ] **Step 5: Commit**

```bash
git add harness/docker_env.py tests/test_docker_env.py
git commit -m "feat: Docker environment manager for per-task container isolation"
```

---

### Task 12: Base Tools (bash, file_read, file_write, file_search)

**Files:**
- Create: `harness/tools/base_tools.py`
- Create: `tests/test_base_tools.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_base_tools.py
from unittest.mock import MagicMock
from harness.tools.base_tools import create_base_tools


class TestBaseTools:
    def test_creates_four_tools(self):
        mock_env = MagicMock()
        tools = create_base_tools(mock_env)
        names = {t["name"] for t in tools}
        assert names == {"bash", "file_read", "file_write", "file_search"}

    def test_bash_calls_docker_execute(self):
        mock_env = MagicMock()
        mock_env.execute.return_value = (0, "hello")
        tools = create_base_tools(mock_env)
        bash = next(t for t in tools if t["name"] == "bash")
        result = bash["handler"](command="echo hello")
        mock_env.execute.assert_called_once_with("echo hello")
        assert "hello" in result

    def test_file_read_calls_docker_cat(self):
        mock_env = MagicMock()
        mock_env.execute.return_value = (0, "file contents")
        tools = create_base_tools(mock_env)
        reader = next(t for t in tools if t["name"] == "file_read")
        result = reader["handler"](path="/workspace/src/lib.rs")
        mock_env.execute.assert_called_once()

    def test_file_write_calls_docker(self):
        mock_env = MagicMock()
        mock_env.execute.return_value = (0, "")
        tools = create_base_tools(mock_env)
        writer = next(t for t in tools if t["name"] == "file_write")
        result = writer["handler"](path="/workspace/src/lib.rs", content="fn main() {}")
        mock_env.execute.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_base_tools.py -v
```

- [ ] **Step 3: Implement base tools**

```python
# harness/tools/base_tools.py
"""Base tools: bash, file_read, file_write, file_search — executed in Docker."""

from __future__ import annotations

from harness.docker_env import DockerEnvironment


def create_base_tools(docker_env: DockerEnvironment) -> list[dict]:
    """Create base tool definitions and handlers bound to a Docker environment."""

    def bash_handler(command: str) -> str:
        exit_code, output = docker_env.execute(command)
        if exit_code != 0:
            return f"Exit code {exit_code}:\n{output}"
        return output

    def file_read_handler(path: str) -> str:
        exit_code, output = docker_env.execute(f"cat {path}")
        if exit_code != 0:
            return f"Error reading {path}: {output}"
        return output

    def file_write_handler(path: str, content: str) -> str:
        # Escape content for shell — use heredoc
        escaped = content.replace("'", "'\\''")
        cmd = f"mkdir -p $(dirname {path}) && cat > {path} << 'BENCHEOF'\n{content}\nBENCHEOF"
        exit_code, output = docker_env.execute(cmd)
        if exit_code != 0:
            return f"Error writing {path}: {output}"
        return f"Written to {path}"

    def file_search_handler(pattern: str, path: str = "/workspace") -> str:
        exit_code, output = docker_env.execute(f"grep -rn '{pattern}' {path} 2>/dev/null | head -50")
        if exit_code != 0:
            return "No matches found"
        return output

    return [
        {
            "name": "bash",
            "schema": {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string", "description": "Shell command to run"}},
                        "required": ["command"],
                    },
                },
            },
            "handler": bash_handler,
        },
        {
            "name": "file_read",
            "schema": {
                "type": "function",
                "function": {
                    "name": "file_read",
                    "description": "Read file contents.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string", "description": "Absolute file path"}},
                        "required": ["path"],
                    },
                },
            },
            "handler": file_read_handler,
        },
        {
            "name": "file_write",
            "schema": {
                "type": "function",
                "function": {
                    "name": "file_write",
                    "description": "Write content to a file (creates parent directories).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Absolute file path"},
                            "content": {"type": "string", "description": "File content to write"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            "handler": file_write_handler,
        },
        {
            "name": "file_search",
            "schema": {
                "type": "function",
                "function": {
                    "name": "file_search",
                    "description": "Search for a pattern in files (grep).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Search pattern"},
                            "path": {"type": "string", "description": "Directory to search", "default": "/workspace"},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            "handler": file_search_handler,
        },
    ]
```

- [ ] **Step 4: Run tests and commit**

```bash
pytest tests/test_base_tools.py -v
git add harness/tools/base_tools.py tests/test_base_tools.py
git commit -m "feat: base tools (bash, file_read, file_write, file_search) for Docker env"
```

---

### Task 13: L2 Evaluator

**Files:**
- Create: `evaluation/execution.py`
- Create: `tests/test_execution.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_execution.py
from unittest.mock import MagicMock
from evaluation.execution import evaluate_execution, L2Result


class TestL2Evaluator:
    def test_compilation_success(self):
        mock_env = MagicMock()
        mock_env.execute.return_value = (0, "Compiling my_contract v0.1.0\n    Finished")
        result = evaluate_execution(
            docker_env=mock_env,
            validation={"compilation": True, "tests": {}},
        )
        assert result.compilation_success is True

    def test_compilation_failure(self):
        mock_env = MagicMock()
        mock_env.execute.return_value = (101, "error[E0308]: mismatched types")
        result = evaluate_execution(
            docker_env=mock_env,
            validation={"compilation": True, "tests": {}},
        )
        assert result.compilation_success is False
        assert "E0308" in result.compilation_error

    def test_fail_to_pass_tests(self):
        mock_env = MagicMock()
        # First call: cargo check passes
        # Second call: cargo test for specific test passes
        mock_env.execute.side_effect = [
            (0, "Finished"),
            (0, "test test_mint ... ok\n\ntest result: ok. 1 passed"),
        ]
        result = evaluate_execution(
            docker_env=mock_env,
            validation={"compilation": True, "tests": {"fail_to_pass": ["test_mint"], "pass_to_pass": []}},
        )
        assert result.compilation_success is True
        assert result.fail_to_pass_rate == 1.0

    def test_pass_to_pass_regression(self):
        mock_env = MagicMock()
        mock_env.execute.side_effect = [
            (0, "Finished"),  # cargo check
            (0, "ok"),        # fail_to_pass
            (101, "FAILED"),  # pass_to_pass regression
        ]
        result = evaluate_execution(
            docker_env=mock_env,
            validation={"compilation": True, "tests": {"fail_to_pass": ["test_new"], "pass_to_pass": ["test_existing"]}},
        )
        assert result.pass_to_pass_rate == 0.0

    def test_result_to_dict(self):
        result = L2Result(
            task_id="test-001",
            compilation_success=True,
            fail_to_pass_rate=0.5,
            pass_to_pass_rate=1.0,
            recovery_success=False,
        )
        d = result.to_dict()
        assert d["compilation_success"] is True
        assert d["fail_to_pass_rate"] == 0.5
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_execution.py -v
```

- [ ] **Step 3: Implement L2 evaluator**

```python
# evaluation/execution.py
"""L2 evaluator — compilation success, test pass rates, recovery rate."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class L2Result:
    """Result of evaluating a single L2 task."""

    task_id: str = ""
    compilation_success: bool = False
    compilation_error: str = ""
    fail_to_pass_rate: float = 0.0
    pass_to_pass_rate: float = 1.0
    recovery_success: bool = False
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "compilation_success": self.compilation_success,
            "compilation_error": self.compilation_error,
            "fail_to_pass_rate": self.fail_to_pass_rate,
            "pass_to_pass_rate": self.pass_to_pass_rate,
            "recovery_success": self.recovery_success,
            "passed": self.passed,
        }


def evaluate_execution(docker_env, validation: dict) -> L2Result:
    """Evaluate code execution in a Docker environment.

    Args:
        docker_env: DockerEnvironment with the agent's code in /workspace
        validation: {"compilation": bool, "tests": {"fail_to_pass": [...], "pass_to_pass": [...]}}
    """
    result = L2Result()

    # Step 1: Compilation check
    if validation.get("compilation"):
        exit_code, output = docker_env.execute(
            "cargo check --target wasm32-unknown-unknown 2>&1"
        )
        result.compilation_success = exit_code == 0
        if not result.compilation_success:
            result.compilation_error = output
            return result

    tests = validation.get("tests", {})

    # Step 2: fail_to_pass tests
    fail_to_pass = tests.get("fail_to_pass", [])
    if fail_to_pass:
        passed = 0
        for test_name in fail_to_pass:
            exit_code, output = docker_env.execute(
                f"cargo test {test_name} 2>&1"
            )
            if exit_code == 0:
                passed += 1
        result.fail_to_pass_rate = passed / len(fail_to_pass)

    # Step 3: pass_to_pass tests (regression check)
    pass_to_pass = tests.get("pass_to_pass", [])
    if pass_to_pass:
        passed = 0
        for test_name in pass_to_pass:
            exit_code, output = docker_env.execute(
                f"cargo test {test_name} 2>&1"
            )
            if exit_code == 0:
                passed += 1
        result.pass_to_pass_rate = passed / len(pass_to_pass)

    result.passed = (
        result.compilation_success
        and result.fail_to_pass_rate == 1.0
        and result.pass_to_pass_rate == 1.0
    )
    return result
```

- [ ] **Step 4: Run tests and commit**

```bash
pytest tests/test_execution.py -v
git add evaluation/execution.py tests/test_execution.py
git commit -m "feat: L2 evaluator with compilation check and test pass rates"
```

---

### Task 14: L2 Task Data and CLI Integration

**Files:**
- Create: `tasks/l2_single_tool/` — 10-15 tasks with workspace files and hidden tests
- Modify: `scripts/run_benchmark.py` — add `run_l2` function

- [ ] **Step 1: Create L2 task structure for a contract creation task**

Create a complete task with workspace, hidden tests, and ground truth:

```
tasks/l2_single_tool/creation/erc20-basic-001/
├── task.yaml
├── workspace/
│   ├── Cargo.toml
│   ├── Stylus.toml
│   ├── rust-toolchain.toml
│   └── src/
│       ├── lib.rs    # Empty — agent must generate
│       └── main.rs
├── tests/
│   └── test_erc20.rs  # Hidden tests for evaluation
└── ground_truth/
    └── lib.rs
```

Write the task.yaml, workspace files, hidden test file, and ground truth for each L2 task. Create 10-15 tasks across creation and bug-fixing categories.

- [ ] **Step 2: Add run_l2 to CLI runner**

Add the `run_l2` function to `scripts/run_benchmark.py` that:
1. Loads L2 tasks
2. For each task: creates Docker container, copies workspace, runs agent (max 3 turns), evaluates with L2 evaluator
3. Generates L2 report

- [ ] **Step 3: Verify L2 runs end-to-end on one task**

```bash
python scripts/run_benchmark.py --layer l2 --model anthropic/claude-sonnet-4 --tasks-dir tasks
```

- [ ] **Step 4: Commit**

```bash
git add tasks/l2_single_tool/ scripts/run_benchmark.py
git commit -m "feat: L2 task data and CLI integration with Docker execution"
```

---

## Milestone 3: L3 Agentic + Full Report (April 15)

### Task 15: MCP Client

**Files:**
- Create: `harness/tools/mcp_client.py`
- Create: `tests/test_mcp_client.py`

- [ ] **Step 1: Write failing tests for MCP client**

Test that the MCP client can connect to a server, list tools, and execute calls. Use mocks for unit tests.

- [ ] **Step 2: Implement MCP client**

```python
# harness/tools/mcp_client.py
"""MCP client for connecting to ARBuilder's MCP server."""

from __future__ import annotations

import asyncio
import json
import logging

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


class MCPClient:
    """Connect to ARBuilder's MCP server and proxy tool calls."""

    def __init__(self, server_command: str = "python", server_args: list[str] | None = None):
        self.server_params = StdioServerParameters(
            command=server_command,
            args=server_args or ["-m", "src.mcp.server"],
        )
        self._session: ClientSession | None = None
        self._tools: list[dict] = []

    async def connect(self) -> None:
        """Connect to the MCP server and load tool definitions."""
        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                self._tools = [
                    self._mcp_to_openai(tool) for tool in tools_response.tools
                ]
                self._session = session

    def get_definitions(self) -> list[dict]:
        """Return tool definitions in OpenAI format."""
        return self._tools

    async def execute(self, name: str, args: dict) -> str:
        """Execute a tool call via MCP."""
        if not self._session:
            raise RuntimeError("Not connected")
        result = await self._session.call_tool(name, args)
        return json.dumps(result.content) if result.content else ""

    @staticmethod
    def _mcp_to_openai(mcp_tool) -> dict:
        """Convert MCP tool definition to OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": mcp_tool.name,
                "description": mcp_tool.description or "",
                "parameters": mcp_tool.inputSchema or {"type": "object", "properties": {}},
            },
        }
```

- [ ] **Step 3: Run tests and commit**

```bash
pytest tests/test_mcp_client.py -v
git add harness/tools/mcp_client.py tests/test_mcp_client.py
git commit -m "feat: MCP client for connecting to ARBuilder server"
```

---

### Task 16: L3 Evaluator (pass^k)

**Files:**
- Create: `evaluation/task_completion.py`
- Create: `tests/test_task_completion.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_task_completion.py
from evaluation.task_completion import evaluate_task_completion, compute_pass_k, L3Result


class TestL3Evaluator:
    def test_task_completion_all_pass(self):
        result = L3Result(
            task_id="test-001",
            compilation_success=True,
            fail_to_pass_rate=1.0,
            pass_to_pass_rate=1.0,
        )
        assert result.completed is True

    def test_task_completion_partial_fail(self):
        result = L3Result(
            task_id="test-001",
            compilation_success=True,
            fail_to_pass_rate=0.5,
            pass_to_pass_rate=1.0,
        )
        assert result.completed is False

    def test_pass_k_all_pass(self):
        results = [True, True, True]
        assert compute_pass_k(results) == 1.0

    def test_pass_k_some_fail(self):
        results = [True, False, True]
        assert compute_pass_k(results) == 0.0  # pass^k requires ALL to pass

    def test_pass_k_all_fail(self):
        results = [False, False, False]
        assert compute_pass_k(results) == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_task_completion.py -v
```

- [ ] **Step 3: Implement L3 evaluator**

```python
# evaluation/task_completion.py
"""L3 evaluator — end-to-end task completion and pass^k consistency."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class L3Result:
    """Result of evaluating a single L3 task run."""

    task_id: str = ""
    compilation_success: bool = False
    fail_to_pass_rate: float = 0.0
    pass_to_pass_rate: float = 1.0
    num_turns: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0

    @property
    def completed(self) -> bool:
        return (
            self.compilation_success
            and self.fail_to_pass_rate == 1.0
            and self.pass_to_pass_rate == 1.0
        )

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "completed": self.completed,
            "compilation_success": self.compilation_success,
            "fail_to_pass_rate": self.fail_to_pass_rate,
            "pass_to_pass_rate": self.pass_to_pass_rate,
            "num_turns": self.num_turns,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
        }


def compute_pass_k(run_results: list[bool]) -> float:
    """Compute pass^k: 1.0 if ALL runs passed, 0.0 otherwise.

    This is stricter than pass@k — it measures consistency.
    """
    if not run_results:
        return 0.0
    return 1.0 if all(run_results) else 0.0


def evaluate_task_completion(docker_env, validation: dict, trajectory) -> L3Result:
    """Evaluate a complete L3 agentic run."""
    from evaluation.execution import evaluate_execution

    l2_result = evaluate_execution(docker_env, validation)
    return L3Result(
        task_id=trajectory.task_id,
        compilation_success=l2_result.compilation_success,
        fail_to_pass_rate=l2_result.fail_to_pass_rate,
        pass_to_pass_rate=l2_result.pass_to_pass_rate,
        num_turns=trajectory.num_turns,
        total_tokens=trajectory.total_tokens,
    )
```

- [ ] **Step 4: Run tests and commit**

```bash
pytest tests/test_task_completion.py -v
git add evaluation/task_completion.py tests/test_task_completion.py
git commit -m "feat: L3 evaluator with pass^k consistency metric"
```

---

### Task 17: L3 Task Data

**Files:**
- Create: `tasks/l3_agentic/` — 15-20 tasks with full workspace, hidden tests, and ground truth

- [ ] **Step 1: Create L3 task directories across all categories**

Create multi-step tasks covering:
- Contract creation (5): ERC20, ERC721, voting, staking, escrow
- Bug fixing (5): storage mapping, borrow checker, SDK migration, event emission, import errors
- Feature addition (3): access control, oracle integration, new endpoint
- dApp scaffolding (2): counter dApp, token dashboard
- Bridging (2): ETH bridge, cross-chain message
- Orbit (2): rollup deployment, AnyTrust config

Each task includes workspace files, hidden tests (fail_to_pass + pass_to_pass), and reference solution.

- [ ] **Step 2: Write hidden tests for each task**

Each task's `tests/` directory contains Rust test files that will be copied into the container AFTER the agent finishes, then executed to evaluate correctness.

- [ ] **Step 3: Commit**

```bash
git add tasks/l3_agentic/
git commit -m "feat: L3 agentic task data — 19 multi-step tasks with hidden tests"
```

---

### Task 18: Full CLI Integration and Cross-Model Report

**Files:**
- Modify: `scripts/run_benchmark.py` — add `run_l3` with pass^k
- Modify: `evaluation/report.py` — add L2Report, L3Report, and cross-model comparison

- [ ] **Step 1: Add L3 runner to CLI**

Add `run_l3` function that:
1. Loads L3 tasks
2. For each task: creates Docker environment, sets up workspace, runs full agent loop (max 15 turns), copies hidden tests in, evaluates
3. Optionally repeats k times for pass^k
4. Generates L3 report

- [ ] **Step 2: Add cross-model comparison to report**

```python
# Add to evaluation/report.py

def compare_models(report_dir: Path) -> str:
    """Generate a cross-model comparison table from saved reports."""
    reports = list(report_dir.glob("*.json"))
    # ... load and format comparison table
```

- [ ] **Step 3: Add --repeat flag for pass^k**

```bash
python scripts/run_benchmark.py --layer l3 --model anthropic/claude-sonnet-4 --repeat 3
```

- [ ] **Step 4: End-to-end test on one L3 task**

- [ ] **Step 5: Commit**

```bash
git add scripts/run_benchmark.py evaluation/report.py
git commit -m "feat: L3 CLI runner with pass^k and cross-model comparison report"
```

- [ ] **Step 6: Update README.md with full usage**

Add L2 and L3 usage instructions, Docker setup, and example report output.

```bash
git add README.md
git commit -m "docs: update README with L2/L3 usage and Docker setup"
```
