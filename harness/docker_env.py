from __future__ import annotations

import io
import tarfile
from pathlib import Path

import docker


class DockerEnvironment:
    """Manages a per-task Docker container lifecycle."""

    def __init__(self, image: str = "arbuilder-bench/stylus-base:latest") -> None:
        self.image = image
        self.client = docker.from_env()
        self.container = None
        self.container_id: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create(self, workspace_dir: Path | None = None) -> None:
        """Start a fresh container. Optionally copy workspace files in."""
        self.container = self.client.containers.run(
            self.image,
            command="sleep infinity",
            detach=True,
            working_dir="/workspace",
        )
        self.container_id = self.container.id

        if workspace_dir is not None and Path(workspace_dir).exists():
            self._copy_to_container(Path(workspace_dir), "/workspace")

    def execute(self, command: str, timeout: int = 120) -> tuple[int, str]:
        """Execute command inside container. Returns (exit_code, output_string)."""
        exit_code, output = self.container.exec_run(
            ["bash", "-c", command],
            workdir="/workspace",
        )
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return exit_code, output

    def copy_file(self, local_path: Path, container_path: str) -> None:
        """Copy a local file into the container using a tar archive."""
        local_path = Path(local_path)
        parent_dir = str(Path(container_path).parent)

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            tar.add(local_path, arcname=local_path.name)
        buf.seek(0)

        self.container.put_archive(parent_dir, buf)

    def destroy(self) -> None:
        """Stop and remove the container. Ignore NotFound errors."""
        if self.container is None:
            return
        try:
            self.container.remove(force=True)
        except docker.errors.NotFound:
            pass
        finally:
            self.container = None
            self.container_id = None

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> DockerEnvironment:
        self.create()
        return self

    def __exit__(self, *args: object) -> None:
        self.destroy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _copy_to_container(self, local_dir: Path, container_dir: str) -> None:
        """Create a tar archive of all files in local_dir and upload to container_dir."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for item in local_dir.rglob("*"):
                if item.is_file():
                    arcname = item.relative_to(local_dir)
                    tar.add(item, arcname=str(arcname))
        buf.seek(0)
        self.container.put_archive(container_dir, buf)
