from __future__ import annotations

import pytest

from evaluation.tool_match import L1Result, evaluate_tool_selection


# ---------------------------------------------------------------------------
# 1. Exact match — single tool, required arg present
# ---------------------------------------------------------------------------
def test_exact_match_single_tool():
    expected = [{"name": "ask_stylus", "required_args": ["query"]}]
    actual = [{"name": "ask_stylus", "args": {"query": "How do I add a button?"}, "id": "c1"}]

    result = evaluate_tool_selection(expected, actual)

    assert result.tool_name_accuracy == 1.0
    assert result.recall == 1.0
    assert result.precision == 1.0
    assert result.arg_completeness == 1.0
    assert result.passed is True
    assert result.false_call is False


# ---------------------------------------------------------------------------
# 2. Wrong tool called
# ---------------------------------------------------------------------------
def test_wrong_tool():
    expected = [{"name": "ask_stylus", "required_args": ["query"]}]
    actual = [{"name": "generate_stylus_code", "args": {"prompt": "make a button"}, "id": "c2"}]

    result = evaluate_tool_selection(expected, actual)

    assert result.tool_name_accuracy == 0.0
    assert result.recall == 0.0
    assert result.passed is False


# ---------------------------------------------------------------------------
# 3. Correct tool but missing required arg
# ---------------------------------------------------------------------------
def test_missing_required_arg():
    expected = [{"name": "ask_stylus", "required_args": ["query"]}]
    # "query" is missing from args
    actual = [{"name": "ask_stylus", "args": {"context": "something"}, "id": "c3"}]

    result = evaluate_tool_selection(expected, actual)

    assert result.tool_name_accuracy == 1.0
    assert result.recall == 1.0
    assert result.arg_completeness == 0.0
    assert result.passed is False


# ---------------------------------------------------------------------------
# 4. Multi-tool: 2 expected, 1 called correctly
# ---------------------------------------------------------------------------
def test_multi_tool_precision_recall():
    expected = [
        {"name": "ask_stylus", "required_args": ["query"]},
        {"name": "generate_stylus_code", "required_args": ["prompt"]},
    ]
    # Only the first tool is called, correctly
    actual = [{"name": "ask_stylus", "args": {"query": "some question"}, "id": "c4"}]

    result = evaluate_tool_selection(expected, actual)

    assert result.recall == 0.5
    assert result.precision == 1.0
    assert result.passed is False


# ---------------------------------------------------------------------------
# 5. False call — no tool expected but one was called
# ---------------------------------------------------------------------------
def test_false_call():
    expected: list[dict] = []
    actual = [{"name": "ask_stylus", "args": {}, "id": "c5"}]

    result = evaluate_tool_selection(expected, actual)

    assert result.false_call is True
    assert result.passed is False


# ---------------------------------------------------------------------------
# 6. No call when none expected
# ---------------------------------------------------------------------------
def test_no_call_when_expected_none():
    expected: list[dict] = []
    actual: list[dict] = []

    result = evaluate_tool_selection(expected, actual)

    assert result.false_call is False
    assert result.passed is True
    assert result.recall == 1.0
    assert result.precision == 1.0
    assert result.arg_completeness == 1.0


# ---------------------------------------------------------------------------
# 7. Extra tool penalises precision
# ---------------------------------------------------------------------------
def test_extra_tools_penalize_precision():
    expected = [{"name": "ask_stylus", "required_args": ["query"]}]
    actual = [
        {"name": "ask_stylus", "args": {"query": "hello"}, "id": "c6"},
        {"name": "generate_stylus_code", "args": {"prompt": "make it"}, "id": "c7"},
    ]

    result = evaluate_tool_selection(expected, actual)

    assert result.recall == 1.0
    assert result.precision == 0.5
    # arg_completeness only covers the expected tool that was called
    assert result.arg_completeness == 1.0
    # passed: recall==1.0 AND arg_completeness==1.0 → True
    assert result.passed is True
