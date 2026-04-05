from __future__ import annotations

from dataclasses import dataclass

from evaluation.execution import evaluate_execution


@dataclass
class L3Result:
    task_id: str = ""
    compilation_success: bool = False
    fail_to_pass_rate: float = 0.0
    pass_to_pass_rate: float = 1.0
    num_turns: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0

    @property
    def completed(self) -> bool:
        return (
            self.compilation_success
            and self.fail_to_pass_rate == 1.0
            and self.pass_to_pass_rate == 1.0
        )

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "completed": self.completed,
            "compilation_success": self.compilation_success,
            "fail_to_pass_rate": self.fail_to_pass_rate,
            "pass_to_pass_rate": self.pass_to_pass_rate,
            "num_turns": self.num_turns,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
        }


def compute_pass_k(run_results: list[bool]) -> float:
    """pass^k: ALL k runs must pass. Returns 1.0 if all True, 0.0 otherwise.

    Returns 0.0 if empty.
    """
    if not run_results:
        return 0.0
    return 1.0 if all(run_results) else 0.0


def evaluate_task_completion(docker_env, validation: dict, trajectory) -> L3Result:
    """Evaluate L3 agentic task completion.

    Reuses the L2 evaluator internally and maps results onto an L3Result,
    enriched with trajectory metadata (num_turns, total_tokens).

    Args:
        docker_env: Duck-typed environment that exposes
                    ``execute(command: str) -> tuple[int, str]``.
        validation: Validation spec forwarded to :func:`evaluate_execution`.
        trajectory: Trajectory object with ``.task_id``, ``.num_turns``, and
                    ``.total_tokens`` properties.

    Returns:
        :class:`L3Result` populated from the L2 evaluation and trajectory data.
    """
    l2_result = evaluate_execution(docker_env, validation)
    return L3Result(
        task_id=trajectory.task_id,
        compilation_success=l2_result.compilation_success,
        fail_to_pass_rate=l2_result.fail_to_pass_rate,
        pass_to_pass_rate=l2_result.pass_to_pass_rate,
        num_turns=trajectory.num_turns,
        total_tokens=trajectory.total_tokens,
    )
