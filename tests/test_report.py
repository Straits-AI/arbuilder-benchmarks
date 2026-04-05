from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.report import L1Report, L3Report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    task_id: str,
    passed: bool,
    category: str = "tool_selection",
    precision: float = 1.0,
    recall: float = 1.0,
    false_call: bool = False,
    expected_tools_count: int = 1,
) -> dict:
    return {
        "task_id": task_id,
        "passed": passed,
        "category": category,
        "precision": precision,
        "recall": recall,
        "false_call": false_call,
        "expected_tools_count": expected_tools_count,
    }


# ---------------------------------------------------------------------------
# 1. overall_accuracy
# ---------------------------------------------------------------------------
def test_overall_accuracy():
    report = L1Report(model="test-model")
    report.results = [
        _make_result("t1", passed=True),
        _make_result("t2", passed=True),
        _make_result("t3", passed=False),
    ]
    # 2 passed out of 3 → 66.666...%
    assert abs(report.overall_accuracy - 2 / 3) < 1e-9


def test_overall_accuracy_empty():
    report = L1Report(model="test-model")
    assert report.overall_accuracy == 0.0


# ---------------------------------------------------------------------------
# 2. by_category
# ---------------------------------------------------------------------------
def test_by_category():
    report = L1Report(model="test-model")
    report.results = [
        _make_result("t1", passed=True,  category="stylus"),
        _make_result("t2", passed=False, category="stylus"),
        _make_result("t3", passed=True,  category="orbit"),
        _make_result("t4", passed=True,  category="orbit"),
    ]
    cats = report.by_category
    assert abs(cats["stylus"] - 0.5) < 1e-9
    assert abs(cats["orbit"] - 1.0) < 1e-9


def test_by_category_unknown_falls_back():
    report = L1Report(model="test-model")
    # result with no "category" key
    report.results = [{"task_id": "t1", "passed": True}]
    cats = report.by_category
    assert "unknown" in cats
    assert cats["unknown"] == 1.0


# ---------------------------------------------------------------------------
# 3. false_call_rate
# ---------------------------------------------------------------------------
def test_false_call_rate():
    report = L1Report(model="test-model")
    # 3 no-tool tasks: 2 made false calls, 1 did not
    report.results = [
        _make_result("t1", passed=False, expected_tools_count=0, false_call=True),
        _make_result("t2", passed=False, expected_tools_count=0, false_call=True),
        _make_result("t3", passed=True,  expected_tools_count=0, false_call=False),
        # this one has expected tools so should not count
        _make_result("t4", passed=True,  expected_tools_count=1, false_call=False),
    ]
    assert abs(report.false_call_rate - 2 / 3) < 1e-9


def test_false_call_rate_no_no_tool_tasks():
    report = L1Report(model="test-model")
    report.results = [_make_result("t1", passed=True, expected_tools_count=1)]
    assert report.false_call_rate == 0.0


# ---------------------------------------------------------------------------
# 4. to_text
# ---------------------------------------------------------------------------
def test_to_text():
    report = L1Report(model="anthropic/claude-sonnet-4")
    report.results = [
        _make_result("t1", passed=True,  category="stylus", precision=1.0, recall=1.0),
        _make_result("t2", passed=False, category="orbit",  precision=0.5, recall=0.5),
    ]
    text = report.to_text()

    assert "anthropic/claude-sonnet-4" in text
    assert "L1 Tool Selection:" in text
    assert "Overall Accuracy:" in text
    assert "50.0%" in text  # 1/2 passed
    assert "Avg Precision:" in text
    assert "Avg Recall:" in text
    assert "False Call Rate:" in text
    assert "By Category:" in text
    assert "stylus" in text
    assert "orbit" in text


# ---------------------------------------------------------------------------
# 5. save and reload
# ---------------------------------------------------------------------------
def test_save(tmp_path: Path):
    report = L1Report(model="test/model")
    report.results = [
        _make_result("t1", passed=True,  category="stylus", precision=1.0, recall=1.0),
        _make_result("t2", passed=False, category="bridge", precision=0.0, recall=0.0,
                     expected_tools_count=0, false_call=True),
    ]

    out_path = tmp_path / "results" / "l1_test.json"
    report.save(out_path)

    assert out_path.exists()
    data = json.loads(out_path.read_text())

    assert data["model"] == "test/model"
    assert abs(data["overall_accuracy"] - 0.5) < 1e-9
    assert "avg_precision" in data
    assert "avg_recall" in data
    assert "false_call_rate" in data
    assert "by_category" in data
    assert len(data["results"]) == 2
    # verify parent dirs were created
    assert out_path.parent.exists()


# ===========================================================================
# L3Report tests
# ===========================================================================

def _make_l3_result(
    task_id: str,
    completed: bool,
    compilation_success: bool = True,
    category: str = "agentic",
    num_turns: int = 3,
) -> dict:
    return {
        "task_id": task_id,
        "completed": completed,
        "compilation_success": compilation_success,
        "fail_to_pass_rate": 1.0 if completed else 0.5,
        "pass_to_pass_rate": 1.0,
        "num_turns": num_turns,
        "total_tokens": 500,
        "total_cost": 0.01,
        "category": category,
    }


# ---------------------------------------------------------------------------
# L3: task_completion_rate
# ---------------------------------------------------------------------------
def test_l3_task_completion_rate():
    report = L3Report(model="test-model")
    report.results = [
        _make_l3_result("t1", completed=True),
        _make_l3_result("t2", completed=True),
        _make_l3_result("t3", completed=False),
    ]
    # 2 completed out of 3 → ~66.7%
    assert abs(report.task_completion_rate - 2 / 3) < 1e-9


def test_l3_task_completion_rate_empty():
    report = L3Report(model="test-model")
    assert report.task_completion_rate == 0.0


# ---------------------------------------------------------------------------
# L3: avg_pass_k
# ---------------------------------------------------------------------------
def test_l3_avg_pass_k():
    report = L3Report(model="test-model")
    report.pass_k_results = {
        "task-001": 1.0,
        "task-002": 0.0,
        "task-003": 1.0,
    }
    # (1.0 + 0.0 + 1.0) / 3 = 2/3
    assert abs(report.avg_pass_k - 2 / 3) < 1e-9


def test_l3_avg_pass_k_empty():
    report = L3Report(model="test-model")
    assert report.avg_pass_k == 0.0


# ---------------------------------------------------------------------------
# L3: compilation_rate
# ---------------------------------------------------------------------------
def test_l3_compilation_rate():
    report = L3Report(model="test-model")
    report.results = [
        _make_l3_result("t1", completed=True,  compilation_success=True),
        _make_l3_result("t2", completed=False, compilation_success=True),
        _make_l3_result("t3", completed=False, compilation_success=False),
    ]
    assert abs(report.compilation_rate - 2 / 3) < 1e-9


# ---------------------------------------------------------------------------
# L3: avg_turns
# ---------------------------------------------------------------------------
def test_l3_avg_turns():
    report = L3Report(model="test-model")
    report.results = [
        _make_l3_result("t1", completed=True,  num_turns=2),
        _make_l3_result("t2", completed=True,  num_turns=4),
        _make_l3_result("t3", completed=False, num_turns=10),  # not completed, excluded
    ]
    # avg of completed: (2 + 4) / 2 = 3.0
    assert abs(report.avg_turns - 3.0) < 1e-9


def test_l3_avg_turns_no_completed():
    report = L3Report(model="test-model")
    report.results = [_make_l3_result("t1", completed=False)]
    assert report.avg_turns == 0.0


# ---------------------------------------------------------------------------
# L3: to_text
# ---------------------------------------------------------------------------
def test_l3_to_text():
    report = L3Report(model="anthropic/claude-sonnet-4")
    report.results = [
        _make_l3_result("t1", completed=True,  category="stylus"),
        _make_l3_result("t2", completed=True,  category="orbit"),
        _make_l3_result("t3", completed=False, category="stylus"),
    ]
    report.pass_k_results = {"t1": 1.0, "t2": 1.0, "t3": 0.0}

    text = report.to_text()

    assert "anthropic/claude-sonnet-4" in text
    assert "L3 Agentic Tasks:" in text
    assert "Task Completion:" in text
    assert "66.7%" in text  # 2/3 completed
    assert "Compilation Rate:" in text
    assert "pass^k Consistency:" in text
    assert "Avg Turns (completed):" in text
    assert "By Category:" in text
    assert "stylus" in text
    assert "orbit" in text


# ---------------------------------------------------------------------------
# L3: by_category
# ---------------------------------------------------------------------------
def test_l3_by_category():
    report = L3Report(model="test-model")
    report.results = [
        _make_l3_result("t1", completed=True,  category="stylus"),
        _make_l3_result("t2", completed=False, category="stylus"),
        _make_l3_result("t3", completed=True,  category="orbit"),
    ]
    cats = report.by_category
    assert abs(cats["stylus"] - 0.5) < 1e-9
    assert abs(cats["orbit"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# L3: save
# ---------------------------------------------------------------------------
def test_l3_save(tmp_path: Path):
    report = L3Report(model="test/model")
    report.results = [
        _make_l3_result("t1", completed=True,  category="stylus"),
        _make_l3_result("t2", completed=False, category="orbit"),
    ]
    report.pass_k_results = {"t1": 1.0, "t2": 0.0}

    out_path = tmp_path / "results" / "l3_test.json"
    report.save(out_path)

    assert out_path.exists()
    data = json.loads(out_path.read_text())

    assert data["model"] == "test/model"
    assert abs(data["task_completion_rate"] - 0.5) < 1e-9
    assert "compilation_rate" in data
    assert "avg_pass_k" in data
    assert "avg_turns" in data
    assert "by_category" in data
    assert "pass_k_results" in data
    assert len(data["results"]) == 2
    assert out_path.parent.exists()
