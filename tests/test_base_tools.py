from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from harness.tools.base_tools import create_base_tools


@pytest.fixture
def docker_env():
    return MagicMock()


@pytest.fixture
def tools(docker_env):
    return create_base_tools(docker_env)


def _get_handler(tools, name):
    for t in tools:
        if t["name"] == name:
            return t["handler"]
    raise KeyError(f"Tool {name!r} not found")


# ---------------------------------------------------------------------------
# Structural tests
# ---------------------------------------------------------------------------


def test_creates_four_tools(tools):
    assert len(tools) == 4
    names = {t["name"] for t in tools}
    assert names == {"bash", "file_read", "file_write", "file_search"}


def test_all_have_schemas(tools):
    for tool in tools:
        assert "schema" in tool, f"Tool {tool['name']!r} missing 'schema'"
        schema = tool["schema"]
        assert schema["type"] == "function"
        func = schema["function"]
        assert "name" in func
        assert "description" in func
        assert "parameters" in func
        params = func["parameters"]
        assert params["type"] == "object"
        assert "properties" in params
        assert "required" in params


# ---------------------------------------------------------------------------
# bash
# ---------------------------------------------------------------------------


def test_bash_success(tools, docker_env):
    docker_env.execute.return_value = (0, "hello")
    handler = _get_handler(tools, "bash")
    result = handler(command="echo hello")
    assert result == "hello"
    docker_env.execute.assert_called_once_with("echo hello")


def test_bash_failure(tools, docker_env):
    docker_env.execute.return_value = (1, "error")
    handler = _get_handler(tools, "bash")
    result = handler(command="bad-command")
    assert result == "Exit code 1:\nerror"


# ---------------------------------------------------------------------------
# file_read
# ---------------------------------------------------------------------------


def test_file_read_success(tools, docker_env):
    docker_env.execute.return_value = (0, "contents")
    handler = _get_handler(tools, "file_read")
    result = handler(path="/workspace/foo.txt")
    assert result == "contents"
    docker_env.execute.assert_called_once_with("cat /workspace/foo.txt")


def test_file_read_error(tools, docker_env):
    docker_env.execute.return_value = (1, "not found")
    handler = _get_handler(tools, "file_read")
    result = handler(path="/workspace/missing.txt")
    assert result == "Error reading /workspace/missing.txt: not found"


# ---------------------------------------------------------------------------
# file_write
# ---------------------------------------------------------------------------


def test_file_write_success(tools, docker_env):
    docker_env.execute.return_value = (0, "")
    handler = _get_handler(tools, "file_write")
    result = handler(path="/workspace/out.txt", content="hello world")
    assert result == "Written to /workspace/out.txt"


# ---------------------------------------------------------------------------
# file_search
# ---------------------------------------------------------------------------


def test_file_search_no_matches(tools, docker_env):
    docker_env.execute.return_value = (1, "")
    handler = _get_handler(tools, "file_search")
    result = handler(pattern="nonexistent")
    assert result == "No matches found"
