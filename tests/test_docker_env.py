from __future__ import annotations

import io
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from harness.docker_env import DockerEnvironment


# ---------------------------------------------------------------------------
# test_create_starts_container
# ---------------------------------------------------------------------------

@patch("harness.docker_env.docker")
def test_create_starts_container(mock_docker):
    mock_client = MagicMock()
    mock_docker.from_env.return_value = mock_client
    mock_container = MagicMock()
    mock_container.id = "abc123"
    mock_client.containers.run.return_value = mock_container

    env = DockerEnvironment(image="test-image")
    env.create()

    mock_client.containers.run.assert_called_once()
    assert env.container_id == "abc123"
    assert env.container is mock_container


# ---------------------------------------------------------------------------
# test_execute_runs_command
# ---------------------------------------------------------------------------

@patch("harness.docker_env.docker")
def test_execute_runs_command(mock_docker):
    mock_client = MagicMock()
    mock_docker.from_env.return_value = mock_client
    mock_container = MagicMock()
    mock_container.id = "exec_container"
    mock_client.containers.run.return_value = mock_container

    # exec_run returns (exit_code, output_bytes)
    mock_container.exec_run.return_value = (0, b"hello world\n")

    env = DockerEnvironment(image="test-image")
    env.create()

    exit_code, output = env.execute("echo hello world")

    mock_container.exec_run.assert_called_once_with(
        ["bash", "-c", "echo hello world"],
        workdir="/workspace",
    )
    assert exit_code == 0
    assert output == "hello world\n"


# ---------------------------------------------------------------------------
# test_destroy_removes_container
# ---------------------------------------------------------------------------

@patch("harness.docker_env.docker")
def test_destroy_removes_container(mock_docker):
    mock_client = MagicMock()
    mock_docker.from_env.return_value = mock_client
    mock_container = MagicMock()
    mock_container.id = "destroy_container"
    mock_client.containers.run.return_value = mock_container

    env = DockerEnvironment(image="test-image")
    env.create()
    env.destroy()

    mock_container.remove.assert_called_once_with(force=True)
    assert env.container is None
    assert env.container_id is None


# ---------------------------------------------------------------------------
# test_context_manager
# ---------------------------------------------------------------------------

@patch("harness.docker_env.docker")
def test_context_manager(mock_docker):
    mock_client = MagicMock()
    mock_docker.from_env.return_value = mock_client
    mock_container = MagicMock()
    mock_container.id = "ctx_container"
    mock_client.containers.run.return_value = mock_container

    with DockerEnvironment(image="test-image") as env:
        # create was called
        mock_client.containers.run.assert_called_once()
        assert env.container_id == "ctx_container"

    # destroy was called after block
    mock_container.remove.assert_called_once_with(force=True)


# ---------------------------------------------------------------------------
# test_destroy_handles_not_found
# ---------------------------------------------------------------------------

@patch("harness.docker_env.docker")
def test_destroy_handles_not_found(mock_docker):
    mock_client = MagicMock()
    mock_docker.from_env.return_value = mock_client
    mock_container = MagicMock()
    mock_container.id = "missing_container"
    mock_client.containers.run.return_value = mock_container

    # Simulate NotFound raised by remove()
    mock_docker.errors.NotFound = type("NotFound", (Exception,), {})
    mock_container.remove.side_effect = mock_docker.errors.NotFound("gone")

    env = DockerEnvironment(image="test-image")
    env.create()

    # Should not raise
    env.destroy()
