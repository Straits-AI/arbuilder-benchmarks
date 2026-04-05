from __future__ import annotations

from dataclasses import dataclass


@dataclass
class L2Result:
    task_id: str = ""
    compilation_success: bool = False
    compilation_error: str = ""
    fail_to_pass_rate: float = 0.0
    pass_to_pass_rate: float = 1.0
    recovery_success: bool = False
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "compilation_success": self.compilation_success,
            "compilation_error": self.compilation_error,
            "fail_to_pass_rate": self.fail_to_pass_rate,
            "pass_to_pass_rate": self.pass_to_pass_rate,
            "recovery_success": self.recovery_success,
            "passed": self.passed,
        }


def _run_tests(docker_env, test_names: list[str]) -> float:
    """Run each named test and return the fraction that exit with code 0.

    Returns 1.0 (vacuously true) when *test_names* is empty.
    """
    if not test_names:
        return 1.0

    passed = 0
    for test_name in test_names:
        exit_code, _output = docker_env.execute(f"cargo test {test_name} 2>&1")
        if exit_code == 0:
            passed += 1

    return passed / len(test_names)


def evaluate_execution(docker_env, validation: dict) -> L2Result:
    """Evaluate compilation success and test pass rates inside *docker_env*.

    Args:
        docker_env: Duck-typed environment that exposes
                    ``execute(command: str) -> tuple[int, str]``.
        validation: Dictionary describing what to check::

            {
                "compilation": True,
                "tests": {
                    "fail_to_pass": ["test_mint", "test_transfer"],
                    "pass_to_pass": ["test_init"],
                },
            }

    Returns:
        :class:`L2Result` populated from the results of the executed checks.
    """
    result = L2Result()

    # ------------------------------------------------------------------ #
    # Step 1: Compilation check                                           #
    # ------------------------------------------------------------------ #
    if validation.get("compilation"):
        exit_code, output = docker_env.execute(
            "cargo check --target wasm32-unknown-unknown 2>&1"
        )
        if exit_code != 0:
            result.compilation_success = False
            result.compilation_error = output
            # Early return — no point running tests if it doesn't compile.
            return result
        result.compilation_success = True
    else:
        # If compilation is not requested, treat it as successful so that
        # test results can still determine the overall passed flag.
        result.compilation_success = True

    # ------------------------------------------------------------------ #
    # Step 2: Test execution                                              #
    # ------------------------------------------------------------------ #
    tests: dict = validation.get("tests") or {}

    fail_to_pass_names: list[str] = tests.get("fail_to_pass", [])
    pass_to_pass_names: list[str] = tests.get("pass_to_pass", [])

    result.fail_to_pass_rate = _run_tests(docker_env, fail_to_pass_names)
    result.pass_to_pass_rate = _run_tests(docker_env, pass_to_pass_names)

    # ------------------------------------------------------------------ #
    # Step 3: Determine overall pass                                      #
    # ------------------------------------------------------------------ #
    result.passed = (
        result.compilation_success
        and result.fail_to_pass_rate == 1.0
        and result.pass_to_pass_rate == 1.0
    )

    return result
