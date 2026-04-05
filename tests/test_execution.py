from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from evaluation.execution import L2Result, evaluate_execution


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_docker_env(*side_effects):
    """Return a MagicMock docker_env whose execute() returns the given side effects in order."""
    mock = MagicMock()
    mock.execute.side_effect = list(side_effects)
    return mock


# ---------------------------------------------------------------------------
# 1. Compilation success
# ---------------------------------------------------------------------------
def test_compilation_success():
    docker_env = _make_docker_env((0, "Finished dev [unoptimized] target(s)"))
    validation = {"compilation": True, "tests": {}}

    result = evaluate_execution(docker_env, validation)

    assert result.compilation_success is True
    assert result.compilation_error == ""


# ---------------------------------------------------------------------------
# 2. Compilation failure
# ---------------------------------------------------------------------------
def test_compilation_failure():
    docker_env = _make_docker_env((101, "error[E0308]: mismatched types"))
    validation = {"compilation": True, "tests": {}}

    result = evaluate_execution(docker_env, validation)

    assert result.compilation_success is False
    assert "E0308" in result.compilation_error


# ---------------------------------------------------------------------------
# 3. Compilation failure returns early — tests are not run
# ---------------------------------------------------------------------------
def test_compilation_failure_returns_early():
    docker_env = _make_docker_env((101, "error[E0308]: mismatched types"))
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint", "test_transfer"],
            "pass_to_pass": ["test_init"],
        },
    }

    result = evaluate_execution(docker_env, validation)

    # execute() should only have been called once (for compilation)
    assert docker_env.execute.call_count == 1
    assert result.compilation_success is False


# ---------------------------------------------------------------------------
# 4. fail_to_pass — all tests pass
# ---------------------------------------------------------------------------
def test_fail_to_pass_all_pass():
    docker_env = _make_docker_env(
        (0, "Finished"),          # compilation
        (0, "test result: ok"),   # test_mint
        (0, "test result: ok"),   # test_transfer
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint", "test_transfer"],
            "pass_to_pass": [],
        },
    }

    result = evaluate_execution(docker_env, validation)

    assert result.fail_to_pass_rate == 1.0


# ---------------------------------------------------------------------------
# 5. fail_to_pass — some tests fail (1 of 2)
# ---------------------------------------------------------------------------
def test_fail_to_pass_some_fail():
    docker_env = _make_docker_env(
        (0, "Finished"),          # compilation
        (0, "test result: ok"),   # test_mint passes
        (1, "FAILED"),            # test_transfer fails
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint", "test_transfer"],
            "pass_to_pass": [],
        },
    }

    result = evaluate_execution(docker_env, validation)

    assert result.fail_to_pass_rate == 0.5


# ---------------------------------------------------------------------------
# 6. pass_to_pass regression — pass_to_pass test fails
# ---------------------------------------------------------------------------
def test_pass_to_pass_regression():
    docker_env = _make_docker_env(
        (0, "Finished"),    # compilation
        (1, "FAILED"),      # test_init regresses
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": [],
            "pass_to_pass": ["test_init"],
        },
    }

    result = evaluate_execution(docker_env, validation)

    assert result.pass_to_pass_rate == 0.0


# ---------------------------------------------------------------------------
# 7. passed=True when compilation + all tests succeed
# ---------------------------------------------------------------------------
def test_passed_when_all_good():
    docker_env = _make_docker_env(
        (0, "Finished"),          # compilation
        (0, "test result: ok"),   # test_mint
        (0, "test result: ok"),   # test_init
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint"],
            "pass_to_pass": ["test_init"],
        },
    }

    result = evaluate_execution(docker_env, validation)

    assert result.passed is True
    assert result.compilation_success is True
    assert result.fail_to_pass_rate == 1.0
    assert result.pass_to_pass_rate == 1.0


# ---------------------------------------------------------------------------
# 8. passed=False when compilation ok but a test fails
# ---------------------------------------------------------------------------
def test_not_passed_when_test_fails():
    docker_env = _make_docker_env(
        (0, "Finished"),    # compilation
        (1, "FAILED"),      # test_mint fails
        (0, "ok"),          # test_init passes
    )
    validation = {
        "compilation": True,
        "tests": {
            "fail_to_pass": ["test_mint"],
            "pass_to_pass": ["test_init"],
        },
    }

    result = evaluate_execution(docker_env, validation)

    assert result.passed is False
    assert result.fail_to_pass_rate == 0.0


# ---------------------------------------------------------------------------
# 9. Empty tests list is vacuously true; passed=True if compilation passes
# ---------------------------------------------------------------------------
def test_empty_tests_is_vacuously_true():
    docker_env = _make_docker_env((0, "Finished"))
    validation = {
        "compilation": True,
        "tests": {},
    }

    result = evaluate_execution(docker_env, validation)

    assert result.fail_to_pass_rate == 1.0
    assert result.pass_to_pass_rate == 1.0
    assert result.passed is True


# ---------------------------------------------------------------------------
# 10. to_dict returns all expected keys
# ---------------------------------------------------------------------------
def test_to_dict():
    result = L2Result(
        task_id="task_001",
        compilation_success=True,
        compilation_error="",
        fail_to_pass_rate=1.0,
        pass_to_pass_rate=1.0,
        recovery_success=False,
        passed=True,
    )
    d = result.to_dict()

    expected_keys = {
        "task_id",
        "compilation_success",
        "compilation_error",
        "fail_to_pass_rate",
        "pass_to_pass_rate",
        "recovery_success",
        "passed",
    }
    assert set(d.keys()) == expected_keys
    assert d["task_id"] == "task_001"
    assert d["compilation_success"] is True
    assert d["passed"] is True
