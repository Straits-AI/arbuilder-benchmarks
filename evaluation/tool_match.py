from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class L1Result:
    task_id: str = ""
    tool_name_accuracy: float = 0.0  # same as recall
    precision: float = 0.0
    recall: float = 0.0
    arg_completeness: float = 0.0
    false_call: bool = False
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "tool_name_accuracy": self.tool_name_accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "arg_completeness": self.arg_completeness,
            "false_call": self.false_call,
            "passed": self.passed,
        }


def _score_against(
    expected_tools: list[dict],
    deduped_calls: list[dict],
) -> L1Result:
    """Internal helper: score a deduplicated actual call list against expected tools.

    Args:
        expected_tools: list of {"name": str, "required_args": [str]}
        deduped_calls:  deduplicated list of {"name": str, "args": dict, ...}

    Returns:
        L1Result (task_id left as default empty string).
    """
    result = L1Result()

    # Case 1: no tool should have been called
    if not expected_tools:
        if not deduped_calls:
            result.tool_name_accuracy = 1.0
            result.precision = 1.0
            result.recall = 1.0
            result.arg_completeness = 1.0
            result.false_call = False
            result.passed = True
        else:
            result.false_call = True
            result.passed = False
        return result

    # Case 2: tools were expected
    expected_names = {t["name"] for t in expected_tools}
    actual_names = [c["name"] for c in deduped_calls]

    correct_names = [n for n in actual_names if n in expected_names]
    correct_count = len(correct_names)

    # precision: fraction of actual calls that were correct
    if deduped_calls:
        result.precision = correct_count / len(deduped_calls)
    else:
        result.precision = 0.0

    # recall / tool_name_accuracy: fraction of expected tools that were called
    result.recall = correct_count / len(expected_tools)
    result.tool_name_accuracy = result.recall

    # arg_completeness: for each expected tool, if it was called check required args
    # Build a lookup from actual call name -> args (use first matching call per name)
    actual_by_name: dict[str, dict] = {}
    for call in deduped_calls:
        name = call["name"]
        if name not in actual_by_name:
            actual_by_name[name] = call.get("args", {}) or {}

    completeness_scores: list[float] = []
    for expected in expected_tools:
        name = expected["name"]
        required_args: list[str] = expected.get("required_args", [])
        if name not in actual_by_name:
            # tool was not called; skip contribution (only score tools that were called)
            continue
        if not required_args:
            # no required args means full completeness for this tool
            completeness_scores.append(1.0)
        else:
            actual_args = actual_by_name[name]
            present = sum(1 for arg in required_args if arg in actual_args)
            completeness_scores.append(present / len(required_args))

    if completeness_scores:
        result.arg_completeness = sum(completeness_scores) / len(completeness_scores)
    else:
        result.arg_completeness = 0.0

    result.passed = result.recall == 1.0 and result.arg_completeness == 1.0
    return result


def evaluate_tool_selection(
    expected_tools: list[dict],
    actual_calls: list[dict],
    also_accept: list[dict] | None = None,
) -> L1Result:
    """Compare an LLM's tool call choices against ground truth.

    Args:
        expected_tools: list of {"name": str, "required_args": [str]}
        actual_calls:   list of {"name": str, "args": dict, "id": str}
        also_accept:    optional list of alternative valid tool selections in the
                        same format as expected_tools.  If provided, the model's
                        calls are evaluated against both lists; the result that
                        produces ``passed=True`` is returned (primary preferred).
                        If neither passes, the result with the higher recall is
                        returned.

    Returns:
        L1Result with precision, recall, arg_completeness, and passed flag.
    """
    # Deduplicate actual_calls by tool name — keep only the first call per unique name.
    seen_names: set[str] = set()
    deduped_calls: list[dict] = []
    for call in actual_calls:
        name = call["name"]
        if name not in seen_names:
            seen_names.add(name)
            deduped_calls.append(call)

    primary = _score_against(expected_tools, deduped_calls)

    if also_accept:
        alternative = _score_against(also_accept, deduped_calls)

        # Prefer whichever passes; if both pass prefer primary; if neither, higher recall.
        if primary.passed:
            return primary
        if alternative.passed:
            return alternative
        # Neither passed — return the one with higher recall.
        return primary if primary.recall >= alternative.recall else alternative

    return primary
