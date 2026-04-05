from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from harness.task_loader import BenchmarkTask, load_task, load_tasks_from_dir


def _write_task(directory: Path, name: str, data: dict) -> Path:
    """Helper: create a subdirectory with a task.yaml inside it."""
    task_dir = directory / name
    task_dir.mkdir(parents=True, exist_ok=True)
    task_file = task_dir / "task.yaml"
    task_file.write_text(yaml.dump(data))
    return task_file


# ---------------------------------------------------------------------------
# 1. Load a single task with all fields present
# ---------------------------------------------------------------------------

def test_load_single_task():
    data = {
        "id": "l1-tool-001",
        "layer": "L1",
        "category": "tool_selection",
        "difficulty": "easy",
        "prompt": "Which tool generates Stylus code?",
        "expected_tools": [{"name": "generate_stylus_code", "required": True}],
        "validation": {"fail_to_pass": [], "pass_to_pass": ["check_output"]},
        "docker_image": "arbuilder-bench/stylus-base:latest",
        "setup_commands": ["cargo build"],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        task_file = Path(tmpdir) / "task.yaml"
        task_file.write_text(yaml.dump(data))

        task = load_task(task_file)

    assert isinstance(task, BenchmarkTask)
    assert task.id == "l1-tool-001"
    assert task.layer == "L1"
    assert task.category == "tool_selection"
    assert task.difficulty == "easy"
    assert task.prompt == "Which tool generates Stylus code?"
    assert task.expected_tools == [{"name": "generate_stylus_code", "required": True}]
    assert task.validation == {"fail_to_pass": [], "pass_to_pass": ["check_output"]}
    assert task.docker_image == "arbuilder-bench/stylus-base:latest"
    assert task.setup_commands == ["cargo build"]


# ---------------------------------------------------------------------------
# 2. Load all tasks from a directory (3 tasks)
# ---------------------------------------------------------------------------

def test_load_tasks_from_directory():
    base_data = {
        "layer": "L1",
        "category": "tool_selection",
        "difficulty": "easy",
        "prompt": "Placeholder prompt.",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        for i in range(1, 4):
            _write_task(root, f"task_{i}", {**base_data, "id": f"task-{i:03d}"})

        tasks = load_tasks_from_dir(root)

    assert len(tasks) == 3
    ids = {t.id for t in tasks}
    assert ids == {"task-001", "task-002", "task-003"}


# ---------------------------------------------------------------------------
# 3. Validation block structure (fail_to_pass / pass_to_pass)
# ---------------------------------------------------------------------------

def test_task_has_validation_fields():
    data = {
        "id": "l2-val-001",
        "layer": "L2",
        "category": "compilation",
        "difficulty": "medium",
        "prompt": "Write a Stylus contract.",
        "validation": {
            "fail_to_pass": ["test_compile_error"],
            "pass_to_pass": ["test_existing_ok"],
        },
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        task_file = Path(tmpdir) / "task.yaml"
        task_file.write_text(yaml.dump(data))

        task = load_task(task_file)

    assert "fail_to_pass" in task.validation
    assert "pass_to_pass" in task.validation
    assert task.validation["fail_to_pass"] == ["test_compile_error"]
    assert task.validation["pass_to_pass"] == ["test_existing_ok"]


# ---------------------------------------------------------------------------
# 4. Layer filtering
# ---------------------------------------------------------------------------

def test_layer_filtering():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)

        l1_data = {"id": "l1-001", "layer": "L1", "category": "c", "difficulty": "easy", "prompt": "p"}
        l2_data = {"id": "l2-001", "layer": "L2", "category": "c", "difficulty": "easy", "prompt": "p"}
        l3_data = {"id": "l3-001", "layer": "L3", "category": "c", "difficulty": "easy", "prompt": "p"}

        _write_task(root, "t1", l1_data)
        _write_task(root, "t2", l2_data)
        _write_task(root, "t3", l3_data)

        l1_tasks = load_tasks_from_dir(root, layer="L1")
        l2_tasks = load_tasks_from_dir(root, layer="L2")
        all_tasks = load_tasks_from_dir(root)

    assert len(l1_tasks) == 1
    assert l1_tasks[0].id == "l1-001"

    assert len(l2_tasks) == 1
    assert l2_tasks[0].id == "l2-001"

    assert len(all_tasks) == 3


# ---------------------------------------------------------------------------
# 5. workspace_dir is resolved when a workspace/ dir exists beside task.yaml
# ---------------------------------------------------------------------------

def test_workspace_dir_resolved():
    data = {
        "id": "ws-001",
        "layer": "L2",
        "category": "compilation",
        "difficulty": "easy",
        "prompt": "Build it.",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        task_dir = Path(tmpdir) / "my_task"
        task_dir.mkdir()

        task_file = task_dir / "task.yaml"
        task_file.write_text(yaml.dump(data))

        workspace = task_dir / "workspace"
        workspace.mkdir()

        task = load_task(task_file)

        # Assertions must live inside the context manager so the temp dir exists.
        assert task.workspace_dir is not None
        assert task.workspace_dir.name == "workspace"
        assert task.workspace_dir.is_dir()


# ---------------------------------------------------------------------------
# 6. also_accept field is loaded from YAML
# ---------------------------------------------------------------------------

def test_also_accept_loaded():
    data = {
        "id": "l1-aa-001",
        "layer": "L1",
        "category": "tool_selection",
        "difficulty": "easy",
        "prompt": "Which tool searches docs?",
        "expected_tools": [{"name": "ask_stylus", "required_args": ["query"]}],
        "also_accept": [{"name": "search_docs", "required_args": ["term"]}],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        task_file = Path(tmpdir) / "task.yaml"
        task_file.write_text(yaml.dump(data))

        task = load_task(task_file)

    assert hasattr(task, "also_accept")
    assert task.also_accept == [{"name": "search_docs", "required_args": ["term"]}]


def test_also_accept_defaults_to_empty_list():
    data = {
        "id": "l1-aa-002",
        "layer": "L1",
        "category": "tool_selection",
        "difficulty": "easy",
        "prompt": "Simple task without also_accept.",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        task_file = Path(tmpdir) / "task.yaml"
        task_file.write_text(yaml.dump(data))

        task = load_task(task_file)

    assert hasattr(task, "also_accept")
    assert task.also_accept == []
