from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from harness.tools.mcp_client import MCPClient, MCP_AVAILABLE


# ---------------------------------------------------------------------------
# Static method tests
# ---------------------------------------------------------------------------


def test_mcp_to_openai_conversion() -> None:
    """_mcp_to_openai converts an MCP tool object to OpenAI function-calling format."""
    mcp_tool = SimpleNamespace(
        name="my_tool",
        description="A helpful tool",
        inputSchema={
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
        },
    )

    result = MCPClient._mcp_to_openai(mcp_tool)

    assert result == {
        "type": "function",
        "function": {
            "name": "my_tool",
            "description": "A helpful tool",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
        },
    }


def test_mcp_to_openai_empty_description() -> None:
    """_mcp_to_openai uses empty string when description is None."""
    mcp_tool = SimpleNamespace(
        name="no_desc_tool",
        description=None,
        inputSchema={"type": "object", "properties": {}},
    )

    result = MCPClient._mcp_to_openai(mcp_tool)

    assert result["function"]["description"] == ""
    assert result["function"]["name"] == "no_desc_tool"


def test_mcp_to_openai_none_schema() -> None:
    """_mcp_to_openai uses default empty schema when inputSchema is None."""
    mcp_tool = SimpleNamespace(
        name="no_schema_tool",
        description="Has no schema",
        inputSchema=None,
    )

    result = MCPClient._mcp_to_openai(mcp_tool)

    assert result["function"]["parameters"] == {"type": "object", "properties": {}}


# ---------------------------------------------------------------------------
# get_definitions before connect
# ---------------------------------------------------------------------------


def test_get_definitions_empty_before_connect() -> None:
    """Before connect(), get_definitions() returns an empty list."""
    client = MCPClient()
    assert client.get_definitions() == []


# ---------------------------------------------------------------------------
# connect raises without MCP SDK
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_connect_raises_without_mcp_sdk() -> None:
    """If MCP_AVAILABLE is False, connect() raises RuntimeError with install hint."""
    with patch("harness.tools.mcp_client.MCP_AVAILABLE", False):
        client = MCPClient()
        with pytest.raises(RuntimeError, match="MCP SDK not installed"):
            await client.connect()


# ---------------------------------------------------------------------------
# Default constructor values
# ---------------------------------------------------------------------------


def test_default_constructor_values() -> None:
    """MCPClient default attributes are set correctly."""
    client = MCPClient()
    assert client.server_command == "python"
    assert client.server_args == ["-m", "src.mcp.server"]
    assert client.server_cwd is None
    assert client._tools == []
    assert client._process is None


def test_custom_constructor_values() -> None:
    """MCPClient accepts custom server_command, server_args, and server_cwd."""
    client = MCPClient(
        server_command="node",
        server_args=["server.js"],
        server_cwd="/tmp/server",
    )
    assert client.server_command == "node"
    assert client.server_args == ["server.js"]
    assert client.server_cwd == "/tmp/server"
