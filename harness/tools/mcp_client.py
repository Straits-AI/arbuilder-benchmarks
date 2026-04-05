from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


class MCPClient:
    """Connects to an ARBuilder MCP server via stdio and proxies tool calls."""

    def __init__(
        self,
        server_command: str = "python",
        server_args: list[str] | None = None,
        server_cwd: str | None = None,
    ) -> None:
        self.server_command = server_command
        self.server_args = server_args or ["-m", "src.mcp.server"]
        self.server_cwd = server_cwd
        self._tools: list[dict] = []
        self._process = None
        self._session: ClientSession | None = None  # type: ignore[type-arg]
        self._exit_stack: AsyncExitStack | None = None

    async def connect(self) -> None:
        """Connect to the MCP server and load tool definitions."""
        if not MCP_AVAILABLE:
            raise RuntimeError("MCP SDK not installed. Run: pip install mcp")

        server_params = StdioServerParameters(
            command=self.server_command,
            args=self.server_args,
            cwd=self.server_cwd,
        )

        self._exit_stack = AsyncExitStack()
        read, write = await self._exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        self._session = await self._exit_stack.enter_async_context(
            ClientSession(read, write)
        )
        await self._session.initialize()

        tools_response = await self._session.list_tools()
        self._tools = [self._mcp_to_openai(tool) for tool in tools_response.tools]

    def get_definitions(self) -> list[dict]:
        """Return tool definitions in OpenAI format."""
        return self._tools

    async def execute(self, name: str, args: dict) -> str:
        """Execute a tool call via MCP protocol."""
        if self._session is None:
            raise RuntimeError("Not connected. Call connect() first.")
        result = await self._session.call_tool(name, args)
        return json.dumps(result, default=str)

    async def disconnect(self) -> None:
        """Disconnect from the MCP server."""
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
        self._session = None
        self._tools = []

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
