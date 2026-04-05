from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import pytest

from harness.agent import AgentHarness
from harness.providers import LLMResponse
from harness.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _text_response(text: str = "Done!", tokens: int = 50) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        usage={"total_tokens": tokens},
        raw={},
    )


def _tool_response(name: str = "bash", args: dict | None = None, tool_id: str = "tc_1", tokens: int = 30) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[{"name": name, "args": args or {"command": "ls"}, "id": tool_id}],
        usage={"total_tokens": tokens},
        raw={},
    )


def _make_provider(*responses: LLMResponse) -> MagicMock:
    provider = MagicMock()
    provider.model = "test-model"
    provider.chat = MagicMock(side_effect=list(responses))
    return provider


def _make_registry(handler=None) -> ToolRegistry:
    registry = ToolRegistry()
    schema = {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
    if handler is None:
        handler = lambda command: f"output of: {command}"
    registry.register("bash", schema, handler)
    return registry


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSimpleTextResponse:
    """Provider returns a text response (no tool calls). Agent completes in 1 turn."""

    def test_simple_text_response(self):
        provider = _make_provider(_text_response("All done!"))
        registry = _make_registry()

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="task-001", prompt="Hello", mode="standard")

        assert trajectory.outcome == "completed"
        assert trajectory.num_turns == 1
        # provider.chat called exactly once
        assert provider.chat.call_count == 1

    def test_trajectory_has_correct_task_id_and_mode(self):
        provider = _make_provider(_text_response())
        registry = _make_registry()

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="my-task", prompt="Do something", mode="vision")

        assert trajectory.task_id == "my-task"
        assert trajectory.mode == "vision"
        assert trajectory.model == "test-model"

    def test_trajectory_records_content(self):
        provider = _make_provider(_text_response("Final answer"))
        registry = _make_registry()

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="t1", prompt="Q", mode="standard")

        assistant_turns = [t for t in trajectory.turns if t["role"] == "assistant"]
        assert len(assistant_turns) == 1
        assert assistant_turns[0]["content"] == "Final answer"


class TestToolCallThenResponse:
    """Provider first returns a tool call, then returns text. Agent completes in 2 turns."""

    def test_tool_call_then_response(self):
        provider = _make_provider(
            _tool_response("bash", {"command": "ls"}, "tc_1"),
            _text_response("Task complete"),
        )
        registry = _make_registry()

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="task-002", prompt="List files", mode="standard")

        assert trajectory.outcome == "completed"
        assert trajectory.num_turns == 2
        assert provider.chat.call_count == 2

    def test_tool_result_recorded_in_trajectory(self):
        provider = _make_provider(
            _tool_response("bash", {"command": "echo hi"}, "tc_1"),
            _text_response("Done"),
        )
        registry = _make_registry(handler=lambda command: "hi")

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="t2", prompt="Echo hi", mode="standard")

        tool_turns = [t for t in trajectory.turns if t["role"] == "tool"]
        assert len(tool_turns) == 1
        assert tool_turns[0]["tool_call_id"] == "tc_1"
        assert tool_turns[0]["content"] == "hi"

    def test_tool_result_appended_to_messages(self):
        """The tool result message must be fed back into the next provider.chat call."""
        provider = _make_provider(
            _tool_response("bash", {"command": "pwd"}, "tc_42"),
            _text_response("Done"),
        )
        registry = _make_registry(handler=lambda command: "/home/user")

        harness = AgentHarness(provider=provider, registry=registry)
        harness.run(task_id="t3", prompt="Where am I?", mode="standard")

        # Second call messages should include tool result
        second_call_messages = provider.chat.call_args_list[1][0][0]
        tool_msgs = [m for m in second_call_messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "tc_42"
        assert tool_msgs[0]["content"] == "/home/user"


class TestMaxTurnsExceeded:
    """Provider always returns tool calls. Agent stops at max_turns with outcome 'max_turns'."""

    def test_max_turns_exceeded(self):
        # Build enough responses for max_turns + 1 (just to be safe)
        max_turns = 5
        responses = [_tool_response("bash", {"command": "ls"}, f"tc_{i}") for i in range(max_turns + 2)]
        provider = _make_provider(*responses)
        registry = _make_registry()

        harness = AgentHarness(provider=provider, registry=registry, max_turns=max_turns)
        trajectory = harness.run(task_id="task-003", prompt="Loop forever", mode="standard")

        assert trajectory.outcome == "max_turns"
        assert provider.chat.call_count == max_turns

    def test_max_turns_default_is_15(self):
        responses = [_tool_response("bash", {"command": "ls"}, f"tc_{i}") for i in range(20)]
        provider = _make_provider(*responses)
        registry = _make_registry()

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="task-default", prompt="Loop", mode="standard")

        assert trajectory.outcome == "max_turns"
        assert provider.chat.call_count == 15


class TestToolErrorIsFedBack:
    """Tool handler raises an exception. The error should appear in the tool result fed back to LLM."""

    def test_tool_error_is_fed_back(self):
        provider = _make_provider(
            _tool_response("bash", {"command": "bad-command"}, "tc_err"),
            _text_response("I saw the error"),
        )

        def failing_handler(command):
            raise RuntimeError("command not found")

        registry = _make_registry(handler=failing_handler)

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="task-004", prompt="Run bad command", mode="standard")

        # Trajectory should record the error
        tool_turns = [t for t in trajectory.turns if t["role"] == "tool"]
        assert len(tool_turns) == 1
        assert "Error: command not found" in tool_turns[0]["content"]

        # The error should also be fed back to the LLM in the second call
        second_call_messages = provider.chat.call_args_list[1][0][0]
        tool_msgs = [m for m in second_call_messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "Error: command not found" in tool_msgs[0]["content"]

        # Agent still completes after recovering
        assert trajectory.outcome == "completed"

    def test_tool_error_does_not_crash_agent(self):
        provider = _make_provider(
            _tool_response("bash", {"command": "fail"}, "tc_1"),
            _text_response("Recovered"),
        )

        def always_fails(command):
            raise ValueError("Something went wrong")

        registry = _make_registry(handler=always_fails)

        harness = AgentHarness(provider=provider, registry=registry)
        trajectory = harness.run(task_id="t5", prompt="Try", mode="standard")

        # Agent must not raise — it wraps the error and continues
        assert trajectory.outcome == "completed"
        tool_turns = [t for t in trajectory.turns if t["role"] == "tool"]
        assert "Error: Something went wrong" in tool_turns[0]["content"]
