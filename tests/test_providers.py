from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock, patch

from harness.providers import LLMProvider, LLMResponse


# ---------------------------------------------------------------------------
# Helpers for LLMResponse.from_api_response tests
# ---------------------------------------------------------------------------

def _make_text_response(content: str = "Hello, world!") -> dict:
    return {
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content, "tool_calls": None},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _make_tool_call_response() -> dict:
    return {
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Paris", "unit": "celsius"}',
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
    }


# ---------------------------------------------------------------------------
# Tests: LLMResponse.from_api_response
# ---------------------------------------------------------------------------

class TestLLMResponseFromApiResponse:
    def test_parse_text_response(self):
        resp = LLMResponse.from_api_response(_make_text_response("Hello"))
        assert resp.content == "Hello"
        assert resp.tool_calls == []
        assert resp.usage["total_tokens"] == 15
        assert resp.finish_reason == "stop"

    def test_parse_tool_call_response(self):
        resp = LLMResponse.from_api_response(_make_tool_call_response())
        assert resp.content is None
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0]["name"] == "get_weather"
        assert resp.tool_calls[0]["args"] == {"location": "Paris", "unit": "celsius"}
        assert resp.tool_calls[0]["id"] == "call_001"
        assert resp.finish_reason == "tool_calls"

    def test_parse_missing_usage_defaults_to_empty(self):
        data = _make_text_response()
        del data["usage"]
        assert LLMResponse.from_api_response(data).usage == {}

    def test_parse_empty_tool_calls_list(self):
        data = _make_text_response("hi")
        data["choices"][0]["message"]["tool_calls"] = []
        assert LLMResponse.from_api_response(data).tool_calls == []


# ---------------------------------------------------------------------------
# Tests: LLMResponse.from_stream_parts
# ---------------------------------------------------------------------------

class TestLLMResponseFromStreamParts:
    def test_text_stream(self):
        resp = LLMResponse.from_stream_parts(
            content="Hello world",
            tool_calls_raw={},
            finish_reason="stop",
            usage={"total_tokens": 10},
        )
        assert resp.content == "Hello world"
        assert resp.tool_calls == []
        assert resp.finish_reason == "stop"

    def test_tool_call_stream(self):
        resp = LLMResponse.from_stream_parts(
            content=None,
            tool_calls_raw={
                0: {"id": "tc_1", "name": "bash", "arguments": '{"command": "ls"}'},
            },
            finish_reason="tool_calls",
            usage={},
        )
        assert resp.has_tool_calls
        assert resp.tool_calls[0]["name"] == "bash"
        assert resp.tool_calls[0]["args"] == {"command": "ls"}

    def test_multiple_tool_calls_sorted_by_index(self):
        resp = LLMResponse.from_stream_parts(
            content=None,
            tool_calls_raw={
                1: {"id": "tc_2", "name": "file_read", "arguments": '{"path": "/a"}'},
                0: {"id": "tc_1", "name": "bash", "arguments": '{"command": "ls"}'},
            },
            finish_reason="tool_calls",
            usage={},
        )
        assert resp.tool_calls[0]["name"] == "bash"
        assert resp.tool_calls[1]["name"] == "file_read"

    def test_empty_content_becomes_none(self):
        resp = LLMResponse.from_stream_parts(
            content="", tool_calls_raw={}, finish_reason="stop", usage={},
        )
        assert resp.content is None

    def test_malformed_arguments_returns_empty_dict(self):
        truncated_json = '{"truncated'
        resp = LLMResponse.from_stream_parts(
            content=None,
            tool_calls_raw={
                0: {"id": "tc_1", "name": "bash", "arguments": truncated_json},
            },
            finish_reason="length",
            usage={},
        )
        assert resp.tool_calls[0]["args"] == {}
        assert resp.finish_reason == "length"


# ---------------------------------------------------------------------------
# Tests: LLMResponse properties
# ---------------------------------------------------------------------------

class TestLLMResponseProperties:
    def test_has_tool_calls_true(self):
        assert LLMResponse.from_api_response(_make_tool_call_response()).has_tool_calls is True

    def test_has_tool_calls_false(self):
        assert LLMResponse.from_api_response(_make_text_response()).has_tool_calls is False

    def test_is_done_true(self):
        assert LLMResponse.from_api_response(_make_text_response("done")).is_done is True

    def test_is_done_false_with_tool_calls(self):
        assert LLMResponse.from_api_response(_make_tool_call_response()).is_done is False

    def test_is_done_false_no_content(self):
        data = _make_text_response()
        data["choices"][0]["message"]["content"] = None
        assert LLMResponse.from_api_response(data).is_done is False


# ---------------------------------------------------------------------------
# Tests: LLMProvider init
# ---------------------------------------------------------------------------

class TestLLMProviderInit:
    def test_requires_api_key(self):
        with pytest.raises(ValueError):
            LLMProvider(model="test", api_key="")

    def test_requires_api_key_none(self):
        with pytest.raises(ValueError):
            LLMProvider(model="test", api_key=None)  # type: ignore

    def test_stores_config(self):
        p = LLMProvider(model="test/model", api_key="sk-test")
        assert p.model == "test/model"
        assert p.base_url == "https://openrouter.ai/api/v1"

    def test_custom_base_url(self):
        p = LLMProvider(model="test", api_key="sk-test", base_url="https://example.com/v1/")
        assert p.base_url == "https://example.com/v1"

    def test_max_retries(self):
        p = LLMProvider(model="test", api_key="sk-test", max_retries=5)
        assert p.max_retries == 5


# ---------------------------------------------------------------------------
# Tests: LLMProvider.chat (streaming)
# ---------------------------------------------------------------------------

def _make_sse_lines(chunks: list[dict], done: bool = True) -> list[str]:
    """Build SSE lines from a list of chunk dicts."""
    lines = []
    for chunk in chunks:
        lines.append(f"data: {json.dumps(chunk)}")
    if done:
        lines.append("data: [DONE]")
    return lines


def _mock_stream_response(status_code: int, sse_lines: list[str]):
    """Create a mock that works as a streaming context manager."""
    mock_stream = MagicMock()
    mock_stream.status_code = status_code
    mock_stream.iter_lines.return_value = iter(sse_lines)
    mock_stream.read.return_value = b'{"error": "test"}'
    return mock_stream


class TestLLMProviderChat:
    def _make_provider(self, max_retries=1) -> LLMProvider:
        return LLMProvider(model="test/model", api_key="sk-test", max_retries=max_retries)

    def test_chat_text_response(self):
        """Streaming text response is assembled correctly."""
        sse = _make_sse_lines([
            {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "world"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])
        mock_stream = _mock_stream_response(200, sse)

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client.stream.return_value.__enter__ = MagicMock(return_value=mock_stream)
            mock_client.stream.return_value.__exit__ = MagicMock(return_value=False)

            resp = self._make_provider().chat([{"role": "user", "content": "hi"}])

        assert resp.content == "Hello world"
        assert resp.tool_calls == []
        assert resp.finish_reason == "stop"

    def test_chat_tool_call_response(self):
        """Streaming tool call deltas are assembled correctly."""
        sse = _make_sse_lines([
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tc_1", "type": "function", "function": {"name": "bash", "arguments": ""}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"comm'}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'and": "ls"}'}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ])
        mock_stream = _mock_stream_response(200, sse)

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client.stream.return_value.__enter__ = MagicMock(return_value=mock_stream)
            mock_client.stream.return_value.__exit__ = MagicMock(return_value=False)

            resp = self._make_provider().chat([{"role": "user", "content": "list files"}])

        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0]["name"] == "bash"
        assert resp.tool_calls[0]["args"] == {"command": "ls"}
        assert resp.tool_calls[0]["id"] == "tc_1"

    def test_chat_fatal_error(self):
        """Fatal HTTP errors (400/401/403) raise RuntimeError immediately."""
        mock_stream = _mock_stream_response(401, [])

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client.stream.return_value.__enter__ = MagicMock(return_value=mock_stream)
            mock_client.stream.return_value.__exit__ = MagicMock(return_value=False)

            with pytest.raises(RuntimeError, match="Non-retryable"):
                self._make_provider().chat([{"role": "user", "content": "hi"}])

    def test_chat_retryable_error_exhausts_retries(self):
        """Retryable errors (429/5xx) retry then raise."""
        mock_stream = _mock_stream_response(429, [])

        with patch("httpx.Client") as MockClient, patch("time.sleep"):
            mock_client = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client.stream.return_value.__enter__ = MagicMock(return_value=mock_stream)
            mock_client.stream.return_value.__exit__ = MagicMock(return_value=False)

            with pytest.raises(RuntimeError, match="retries exhausted"):
                self._make_provider(max_retries=2).chat([{"role": "user", "content": "hi"}])

    def test_chat_truncation_retries_with_more_tokens(self):
        """On finish_reason='length', retries with 1.5x max_tokens."""
        # First call: truncated. Second call: success.
        truncated_sse = _make_sse_lines([
            {"choices": [{"delta": {"content": "partial"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
        ])
        success_sse = _make_sse_lines([
            {"choices": [{"delta": {"content": "full response"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])

        call_count = [0]

        def make_stream_ctx(*args, **kwargs):
            ctx = MagicMock()
            if call_count[0] == 0:
                mock = _mock_stream_response(200, truncated_sse)
            else:
                mock = _mock_stream_response(200, success_sse)
            call_count[0] += 1
            ctx.__enter__ = MagicMock(return_value=mock)
            ctx.__exit__ = MagicMock(return_value=False)
            return ctx

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client.stream.side_effect = make_stream_ctx

            resp = self._make_provider(max_retries=3).chat(
                [{"role": "user", "content": "hi"}], max_tokens=4096
            )

        assert resp.content == "full response"
        assert resp.finish_reason == "stop"

    def test_chat_usage_from_stream(self):
        """Usage sent in final chunk is captured."""
        sse = _make_sse_lines([
            {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"total_tokens": 42}},
        ])
        mock_stream = _mock_stream_response(200, sse)

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client.stream.return_value.__enter__ = MagicMock(return_value=mock_stream)
            mock_client.stream.return_value.__exit__ = MagicMock(return_value=False)

            resp = self._make_provider().chat([{"role": "user", "content": "hi"}])

        assert resp.usage.get("total_tokens") == 42


# ---------------------------------------------------------------------------
# Tests: context manager
# ---------------------------------------------------------------------------

class TestLLMProviderContextManager:
    def test_context_manager_returns_provider(self):
        p = LLMProvider(model="test", api_key="sk-key")
        with p as pp:
            assert pp is p

    def test_close_does_not_raise(self):
        LLMProvider(model="test", api_key="sk-key").close()
