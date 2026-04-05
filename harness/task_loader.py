from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class BenchmarkTask:
    id: str
    layer: str
    category: str
    difficulty: str
    prompt: str
    expected_tools: list[dict] = field(default_factory=list)
    also_accept: list[dict] = field(default_factory=list)
    validation: dict = field(default_factory=dict)
    docker_image: str = "arbuilder-bench/stylus-base:latest"
    setup_commands: list[str] = field(default_factory=list)
    workspace_dir: Path | None = None  # resolved at load time


def load_task(path: Path) -> BenchmarkTask:
    """Read a YAML file and return a BenchmarkTask.

    If a ``workspace/`` directory exists next to the YAML file, its path is
    stored in ``workspace_dir``.
    """
    path = Path(path)
    raw: dict = yaml.safe_load(path.read_text())

    workspace_candidate = path.parent / "workspace"
    workspace_dir = workspace_candidate if workspace_candidate.is_dir() else None

    return BenchmarkTask(
        id=raw["id"],
        layer=raw["layer"],
        category=raw["category"],
        difficulty=raw["difficulty"],
        prompt=raw["prompt"],
        expected_tools=raw.get("expected_tools", []),
        also_accept=raw.get("also_accept", []),
        validation=raw.get("validation", {}),
        docker_image=raw.get("docker_image", "arbuilder-bench/stylus-base:latest"),
        setup_commands=raw.get("setup_commands", []),
        workspace_dir=workspace_dir,
    )


def load_tasks_from_dir(
    directory: Path,
    layer: str | None = None,
) -> list[BenchmarkTask]:
    """Recursively find all ``task.yaml`` files under *directory*.

    Args:
        directory: Root path to search.
        layer: If provided, only tasks whose ``layer`` field matches are
               included.

    Returns:
        A list of :class:`BenchmarkTask` instances sorted by their ``id``.
    """
    directory = Path(directory)
    tasks: list[BenchmarkTask] = []

    for yaml_path in sorted(directory.rglob("task.yaml")):
        task = load_task(yaml_path)
        if layer is not None and task.layer != layer:
            continue
        tasks.append(task)

    tasks.sort(key=lambda t: t.id)
    return tasks
