from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from evaluation.task_completion import L3Result, compute_pass_k, evaluate_task_completion


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_docker_env(*side_effects):
    """Return a MagicMock docker_env whose execute() returns the given side effects in order."""
    mock = MagicMock()
    mock.execute.side_effect = list(side_effects)
    return mock


def _make_trajectory(task_id="task-001", num_turns=3, total_tokens=500):
    mock = MagicMock()
    mock.task_id = task_id
    mock.num_turns = num_turns
    mock.total_tokens = total_tokens
    return mock


# ---------------------------------------------------------------------------
# 1. L3Result.completed — all pass
# ---------------------------------------------------------------------------
def test_completed_all_pass():
    result = L3Result(
        task_id="task-001",
        compilation_success=True,
        fail_to_pass_rate=1.0,
        pass_to_pass_rate=1.0,
    )
    assert result.completed is True


# ---------------------------------------------------------------------------
# 2. L3Result.completed — partial fail_to_pass
# ---------------------------------------------------------------------------
def test_not_completed_partial():
    result = L3Result(
        task_id="task-002",
        compilation_success=True,
        fail_to_pass_rate=0.5,
        pass_to_pass_rate=1.0,
    )
    assert result.completed is False


# ---------------------------------------------------------------------------
# 3. compute_pass_k — all pass
# ---------------------------------------------------------------------------
def test_pass_k_all_pass():
    assert compute_pass_k([True, True, True]) == 1.0


# ---------------------------------------------------------------------------
# 4. compute_pass_k — some fail
# ---------------------------------------------------------------------------
def test_pass_k_some_fail():
    assert compute_pass_k([True, False, True]) == 0.0


# ---------------------------------------------------------------------------
# 5. compute_pass_k — empty list
# ---------------------------------------------------------------------------
def test_pass_k_empty():
    assert compute_pass_k([]) == 0.0


# ---------------------------------------------------------------------------
# 6. evaluate_task_completion — mock docker_env and trajectory
# ---------------------------------------------------------------------------
def test_evaluate_task_completion():
    docker_env = _make_docker_env(
        (0, "Finished"),          # compilation
        (0, "test result: ok"),   # fail_to_pass test
        (0, "test result: ok"),   # pass_to_pass test
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint"],
            "pass_to_pass": ["test_init"],
        },
    }
    trajectory = _make_trajectory(task_id="task-xyz", num_turns=5, total_tokens=1234)

    result = evaluate_task_completion(docker_env, validation, trajectory)

    assert result.task_id == "task-xyz"
    assert result.compilation_success is True
    assert result.fail_to_pass_rate == 1.0
    assert result.pass_to_pass_rate == 1.0
    assert result.num_turns == 5
    assert result.total_tokens == 1234
    assert result.completed is True


# ---------------------------------------------------------------------------
# 7. to_dict — verify all expected keys present
# ---------------------------------------------------------------------------
def test_to_dict():
    result = L3Result(
        task_id="task-001",
        compilation_success=True,
        fail_to_pass_rate=1.0,
        pass_to_pass_rate=1.0,
        num_turns=4,
        total_tokens=800,
        total_cost=0.05,
    )
    d = result.to_dict()

    expected_keys = {
        "task_id",
        "completed",
        "compilation_success",
        "fail_to_pass_rate",
        "pass_to_pass_rate",
        "num_turns",
        "total_tokens",
        "total_cost",
    }
    assert set(d.keys()) == expected_keys
    assert d["task_id"] == "task-001"
    assert d["completed"] is True
    assert d["compilation_success"] is True
    assert d["fail_to_pass_rate"] == 1.0
    assert d["pass_to_pass_rate"] == 1.0
    assert d["num_turns"] == 4
    assert d["total_tokens"] == 800
    assert d["total_cost"] == 0.05


# ---------------------------------------------------------------------------
# 8. L3Result defaults — compilation_success=False means completed=False
# ---------------------------------------------------------------------------
def test_not_completed_no_compilation():
    result = L3Result(
        task_id="task-003",
        compilation_success=False,
        fail_to_pass_rate=1.0,
        pass_to_pass_rate=1.0,
    )
    assert result.completed is False


# ---------------------------------------------------------------------------
# 9. evaluate_task_completion — compilation failure
# ---------------------------------------------------------------------------
def test_evaluate_task_completion_compilation_failure():
    docker_env = _make_docker_env(
        (1, "error[E0308]: mismatched types"),  # compilation fails
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint"],
            "pass_to_pass": [],
        },
    }
    trajectory = _make_trajectory(task_id="task-fail", num_turns=2, total_tokens=100)

    result = evaluate_task_completion(docker_env, validation, trajectory)

    assert result.task_id == "task-fail"
    assert result.compilation_success is False
    assert result.completed is False
    assert result.num_turns == 2
    assert result.total_tokens == 100
