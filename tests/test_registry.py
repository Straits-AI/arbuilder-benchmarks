from __future__ import annotations

import pytest

from harness.tools.registry import ToolRegistry
from harness.tools.arbuilder_defs import ARBUILDER_TOOL_DEFINITIONS


# ---------------------------------------------------------------------------
# ToolRegistry tests
# ---------------------------------------------------------------------------

def test_register_and_list() -> None:
    registry = ToolRegistry()
    schema = {
        "type": "function",
        "function": {
            "name": "my_tool",
            "description": "A test tool",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
        },
    }
    registry.register("my_tool", schema, lambda x: x)
    definitions = registry.get_definitions()
    assert len(definitions) == 1
    assert definitions[0] == schema


def test_execute_calls_handler() -> None:
    registry = ToolRegistry()
    schema = {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo tool",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    registry.register("echo", schema, lambda msg: f"echo:{msg}")
    result = registry.execute("echo", {"msg": "hello"})
    assert result == "echo:hello"


def test_execute_unknown_tool_raises() -> None:
    registry = ToolRegistry()
    with pytest.raises(KeyError):
        registry.execute("nonexistent_tool", {})


def test_get_tool_names() -> None:
    registry = ToolRegistry()
    schema_a = {
        "type": "function",
        "function": {
            "name": "tool_a",
            "description": "A",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    schema_b = {
        "type": "function",
        "function": {
            "name": "tool_b",
            "description": "B",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    registry.register("tool_a", schema_a, lambda: "a")
    registry.register("tool_b", schema_b, lambda: "b")
    names = registry.get_tool_names()
    assert sorted(names) == ["tool_a", "tool_b"]


# ---------------------------------------------------------------------------
# ARBUILDER_TOOL_DEFINITIONS tests
# ---------------------------------------------------------------------------

def test_definitions_load() -> None:
    assert len(ARBUILDER_TOOL_DEFINITIONS) == 19


def test_all_have_required_fields() -> None:
    for entry in ARBUILDER_TOOL_DEFINITIONS:
        assert entry.get("type") == "function", f"Missing type=function in {entry}"
        fn = entry.get("function", {})
        assert "name" in fn, f"Missing name in {entry}"
        assert "description" in fn, f"Missing description in {entry}"
        assert "parameters" in fn, f"Missing parameters in {entry}"


def test_known_tools_present() -> None:
    names = {entry["function"]["name"] for entry in ARBUILDER_TOOL_DEFINITIONS}
    expected = {
        # M1 Stylus
        "get_stylus_context",
        "generate_stylus_code",
        "ask_stylus",
        "generate_tests",
        "get_workflow",
        "validate_stylus_code",
        # M2 SDK
        "generate_bridge_code",
        "generate_messaging_code",
        "ask_bridging",
        # M3 dApp
        "generate_backend",
        "generate_frontend",
        "generate_indexer",
        "generate_oracle",
        "orchestrate_dapp",
        # M4 Orbit
        "generate_orbit_config",
        "generate_orbit_deployment",
        "generate_validator_setup",
        "ask_orbit",
        "orchestrate_orbit",
    }
    assert names == expected
