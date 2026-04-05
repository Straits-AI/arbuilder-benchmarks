from __future__ import annotations

from typing import Callable


class ToolRegistry:
    """Simple registry that maps tool names to schemas and callable handlers."""

    def __init__(self) -> None:
        # name -> {"schema": dict, "handler": Callable}
        self._tools: dict[str, dict] = {}

    def register(self, name: str, schema: dict, handler: Callable) -> None:
        """Register a tool with its OpenAI-format schema and a handler callable."""
        self._tools[name] = {"schema": schema, "handler": handler}

    def get_definitions(self) -> list[dict]:
        """Return the list of all registered tool schemas."""
        return [entry["schema"] for entry in self._tools.values()]

    def get_tool_names(self) -> list[str]:
        """Return the list of all registered tool names."""
        return list(self._tools.keys())

    def execute(self, name: str, args: dict) -> str:
        """Execute a registered tool by name, passing args as keyword arguments.

        Raises:
            KeyError: if the tool name is not registered.
        """
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        handler = self._tools[name]["handler"]
        return handler(**args)
