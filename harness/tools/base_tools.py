from __future__ import annotations

from typing import Any


def create_base_tools(docker_env: Any) -> list[dict]:
    """Return the four base tools that execute inside a Docker container.

    Parameters
    ----------
    docker_env:
        Any object that exposes ``execute(command: str) -> tuple[int, str]``.

    Returns
    -------
    list[dict]
        Each element has ``name``, ``schema`` (OpenAI function-calling format),
        and ``handler`` (callable).
    """

    # ------------------------------------------------------------------
    # bash
    # ------------------------------------------------------------------

    def _bash_handler(command: str) -> str:
        exit_code, output = docker_env.execute(command)
        if exit_code != 0:
            return f"Exit code {exit_code}:\n{output}"
        return output

    bash_tool = {
        "name": "bash",
        "schema": {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to run",
                        }
                    },
                    "required": ["command"],
                },
            },
        },
        "handler": _bash_handler,
    }

    # ------------------------------------------------------------------
    # file_read
    # ------------------------------------------------------------------

    def _file_read_handler(path: str) -> str:
        exit_code, output = docker_env.execute(f"cat {path}")
        if exit_code != 0:
            return f"Error reading {path}: {output}"
        return output

    file_read_tool = {
        "name": "file_read",
        "schema": {
            "type": "function",
            "function": {
                "name": "file_read",
                "description": "Read the contents of a file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Absolute path to the file to read",
                        }
                    },
                    "required": ["path"],
                },
            },
        },
        "handler": _file_read_handler,
    }

    # ------------------------------------------------------------------
    # file_write
    # ------------------------------------------------------------------

    def _file_write_handler(path: str, content: str) -> str:
        command = (
            f"mkdir -p $(dirname {path}) && cat > {path} << 'BENCHEOF'\n"
            f"{content}\n"
            f"BENCHEOF"
        )
        exit_code, output = docker_env.execute(command)
        if exit_code != 0:
            return f"Error writing {path}: {output}"
        return f"Written to {path}"

    file_write_tool = {
        "name": "file_write",
        "schema": {
            "type": "function",
            "function": {
                "name": "file_write",
                "description": "Write content to a file in the workspace, creating parent directories as needed.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Absolute path to the file to write",
                        },
                        "content": {
                            "type": "string",
                            "description": "Content to write into the file",
                        },
                    },
                    "required": ["path", "content"],
                },
            },
        },
        "handler": _file_write_handler,
    }

    # ------------------------------------------------------------------
    # file_search
    # ------------------------------------------------------------------

    def _file_search_handler(pattern: str, path: str = "/workspace") -> str:
        exit_code, output = docker_env.execute(
            f"grep -rn '{pattern}' {path} 2>/dev/null | head -50"
        )
        if exit_code != 0:
            return "No matches found"
        return output

    file_search_tool = {
        "name": "file_search",
        "schema": {
            "type": "function",
            "function": {
                "name": "file_search",
                "description": "Search for a pattern in files within the workspace using grep.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Regular expression pattern to search for",
                        },
                        "path": {
                            "type": "string",
                            "description": "Directory to search in (default: /workspace)",
                        },
                    },
                    "required": ["pattern"],
                },
            },
        },
        "handler": _file_search_handler,
    }

    return [bash_tool, file_read_tool, file_write_tool, file_search_tool]
