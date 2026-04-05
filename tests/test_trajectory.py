from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from harness.trajectory import Trajectory


def make_trajectory(**kwargs) -> Trajectory:
    defaults = dict(
        task_id="task-001",
        model="gpt-4o",
        mode="standard",
        start_time=time.time(),
    )
    defaults.update(kwargs)
    return Trajectory(**defaults)


class TestInit:
    def test_init(self):
        t = make_trajectory(task_id="t1", model="gpt-4o", mode="vision")
        assert t.task_id == "t1"
        assert t.model == "gpt-4o"
        assert t.mode == "vision"
        assert t.turns == []
        assert t.outcome == "incomplete"
        assert t.end_time is None
        assert isinstance(t.start_time, float)


class TestLogAssistantTurn:
    def test_log_assistant_turn_appends(self):
        t = make_trajectory()
        t.log_assistant(
            content="Hello",
            tool_calls=[{"id": "tc1", "name": "my_tool"}],
            tokens={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        assert len(t.turns) == 1
        turn = t.turns[0]
        assert turn["role"] == "assistant"
        assert turn["content"] == "Hello"
        assert turn["tool_calls"] == [{"id": "tc1", "name": "my_tool"}]
        assert turn["tokens"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        assert "timestamp" in turn

    def test_log_assistant_turn_timestamp_is_float(self):
        t = make_trajectory()
        t.log_assistant(content="Hi", tool_calls=[], tokens={})
        assert isinstance(t.turns[0]["timestamp"], float)


class TestLogToolResult:
    def test_log_tool_result_appends(self):
        t = make_trajectory()
        t.log_tool_result(
            tool_call_id="tc-42",
            content="result content",
            latency_ms=123.5,
        )
        assert len(t.turns) == 1
        turn = t.turns[0]
        assert turn["role"] == "tool"
        assert turn["tool_call_id"] == "tc-42"
        assert turn["content"] == "result content"
        assert turn["latency_ms"] == 123.5
        assert "timestamp" in turn

    def test_log_tool_result_timestamp_is_float(self):
        t = make_trajectory()
        t.log_tool_result(tool_call_id="x", content="y", latency_ms=0.0)
        assert isinstance(t.turns[0]["timestamp"], float)


class TestFinalize:
    def test_finalize_sets_outcome_and_end_time(self):
        t = make_trajectory()
        assert t.end_time is None
        t.finalize("success")
        assert t.outcome == "success"
        assert isinstance(t.end_time, float)

    def test_finalize_different_outcomes(self):
        for outcome in ("success", "failure", "timeout", "incomplete"):
            t = make_trajectory()
            t.finalize(outcome)
            assert t.outcome == outcome


class TestProperties:
    def test_total_tokens_empty(self):
        t = make_trajectory()
        assert t.total_tokens == 0

    def test_total_tokens_sums_assistant_turns(self):
        t = make_trajectory()
        t.log_assistant(content="a", tool_calls=[], tokens={"total_tokens": 10})
        t.log_tool_result(tool_call_id="tc1", content="r", latency_ms=0)
        t.log_assistant(content="b", tool_calls=[], tokens={"total_tokens": 25})
        assert t.total_tokens == 35

    def test_total_tokens_missing_key(self):
        t = make_trajectory()
        t.log_assistant(content="a", tool_calls=[], tokens={})
        t.log_assistant(content="b", tool_calls=[], tokens={"total_tokens": 7})
        assert t.total_tokens == 7

    def test_total_latency_ms(self):
        start = 1000.0
        t = make_trajectory(start_time=start)
        t.finalize("success")
        # end_time set during finalize; latency must be non-negative
        assert t.total_latency_ms >= 0

    def test_total_latency_ms_calculation(self):
        t = make_trajectory(start_time=1000.0)
        t._end_time = 1001.5  # directly set for determinism
        # patch end_time property
        t.end_time = 1001.5
        assert t.total_latency_ms == pytest.approx(1500.0)

    def test_num_turns_counts_assistant_turns(self):
        t = make_trajectory()
        assert t.num_turns == 0
        t.log_assistant(content="a", tool_calls=[], tokens={})
        assert t.num_turns == 1
        t.log_tool_result(tool_call_id="tc", content="r", latency_ms=0)
        assert t.num_turns == 1  # tool turns don't count
        t.log_assistant(content="b", tool_calls=[], tokens={})
        assert t.num_turns == 2


class TestToDict:
    def test_to_dict_keys(self):
        t = make_trajectory()
        t.finalize("success")
        d = t.to_dict()
        assert set(d.keys()) == {
            "task_id", "model", "mode", "turns",
            "total_tokens", "total_latency_ms", "num_turns", "outcome",
        }

    def test_to_dict_values(self):
        t = make_trajectory(task_id="t99", model="claude-3", mode="text")
        t.log_assistant(content="hi", tool_calls=[], tokens={"total_tokens": 42})
        t.finalize("success")
        d = t.to_dict()
        assert d["task_id"] == "t99"
        assert d["model"] == "claude-3"
        assert d["mode"] == "text"
        assert d["outcome"] == "success"
        assert d["total_tokens"] == 42
        assert d["num_turns"] == 1
        assert len(d["turns"]) == 1


class TestSaveAndLoad:
    def test_save_and_load(self, tmp_path):
        t = make_trajectory(task_id="save-test", model="gpt-4o", mode="standard")
        t.log_assistant(
            content="Step 1",
            tool_calls=[],
            tokens={"total_tokens": 20},
        )
        t.log_tool_result(tool_call_id="tc1", content="ok", latency_ms=50.0)
        t.finalize("success")

        out = tmp_path / "runs" / "trajectory.json"
        t.save(out)

        assert out.exists()
        loaded = json.loads(out.read_text())

        assert loaded["task_id"] == "save-test"
        assert loaded["model"] == "gpt-4o"
        assert loaded["outcome"] == "success"
        assert loaded["total_tokens"] == 20
        assert loaded["num_turns"] == 1
        assert len(loaded["turns"]) == 2

    def test_save_creates_parent_dirs(self, tmp_path):
        t = make_trajectory()
        t.finalize("success")
        deep = tmp_path / "a" / "b" / "c" / "traj.json"
        t.save(deep)
        assert deep.exists()
