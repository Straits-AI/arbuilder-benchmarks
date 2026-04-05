from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.report import L1Report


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
