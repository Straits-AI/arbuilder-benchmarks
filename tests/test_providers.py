from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

import pytest

from harness.providers import LLMProvider, LLMResponse


# ---------------------------------------------------------------------------
# LLMResponse.from_api_response helpers
# ---------------------------------------------------------------------------

def _make_text_response(content: str = "Hello, world!") -> dict:
    return {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _make_tool_call_response() -> dict:
    return {
        "id": "chatcmpl-xyz789",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_001",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "Paris", "unit": "celsius"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
    }


# ---------------------------------------------------------------------------
# Tests: LLMResponse parsing
# ---------------------------------------------------------------------------

class TestLLMResponseFromApiResponse:
    def test_parse_text_response(self):
        data = _make_text_response("Hello, world!")
        resp = LLMResponse.from_api_response(data)

        assert resp.content == "Hello, world!"
        assert resp.tool_calls == []
        assert resp.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        assert resp.raw is data

    def test_parse_tool_call_response(self):
        data = _make_tool_call_response()
        resp = LLMResponse.from_api_response(data)

        assert resp.content is None
        assert len(resp.tool_calls) == 1
        tc = resp.tool_calls[0]
        assert tc["name"] == "get_weather"
        assert tc["id"] == "call_001"
        # arguments must be parsed from JSON string → dict
        assert tc["args"] == {"location": "Paris", "unit": "celsius"}

    def test_parse_missing_usage_defaults_to_empty_dict(self):
        data = _make_text_response()
        del data["usage"]
        resp = LLMResponse.from_api_response(data)
        assert resp.usage == {}

    def test_parse_empty_tool_calls_list(self):
        """tool_calls key present but empty list should yield []."""
        data = _make_text_response("hi")
        data["choices"][0]["message"]["tool_calls"] = []
        resp = LLMResponse.from_api_response(data)
        assert resp.tool_calls == []


# ---------------------------------------------------------------------------
# Tests: LLMResponse properties
# ---------------------------------------------------------------------------

class TestLLMResponseProperties:
    def test_has_tool_calls_true(self):
        resp = LLMResponse.from_api_response(_make_tool_call_response())
        assert resp.has_tool_calls is True

    def test_has_tool_calls_false(self):
        resp = LLMResponse.from_api_response(_make_text_response())
        assert resp.has_tool_calls is False

    def test_is_done_true_when_text_and_no_tool_calls(self):
        resp = LLMResponse.from_api_response(_make_text_response("done"))
        assert resp.is_done is True

    def test_is_done_false_when_tool_calls(self):
        resp = LLMResponse.from_api_response(_make_tool_call_response())
        assert resp.is_done is False

    def test_is_done_false_when_no_content_no_tool_calls(self):
        data = _make_text_response()
        data["choices"][0]["message"]["content"] = None
        resp = LLMResponse.from_api_response(data)
        assert resp.is_done is False


# ---------------------------------------------------------------------------
# Tests: LLMProvider initialisation
# ---------------------------------------------------------------------------

class TestLLMProviderInit:
    def test_init_requires_api_key_raises_on_empty_string(self):
        with pytest.raises(ValueError):
            LLMProvider(model="gpt-4o", api_key="")

    def test_init_requires_api_key_raises_on_none(self):
        with pytest.raises(ValueError):
            LLMProvider(model="gpt-4o", api_key=None)  # type: ignore[arg-type]

    def test_init_stores_model(self):
        provider = LLMProvider(model="anthropic/claude-3-5-sonnet", api_key="sk-test-key")
        assert provider.model == "anthropic/claude-3-5-sonnet"

    def test_init_default_base_url(self):
        provider = LLMProvider(model="gpt-4o", api_key="sk-test-key")
        assert provider.base_url == "https://openrouter.ai/api/v1"

    def test_init_custom_base_url(self):
        provider = LLMProvider(
            model="gpt-4o", api_key="sk-test-key", base_url="https://example.com/v1"
        )
        assert provider.base_url == "https://example.com/v1"

    def test_init_stores_max_retries(self):
        provider = LLMProvider(model="gpt-4o", api_key="sk-test-key", max_retries=5)
        assert provider.max_retries == 5


# ---------------------------------------------------------------------------
# Tests: LLMProvider.chat
# ---------------------------------------------------------------------------

def _mock_httpx_response(status_code: int, body: dict) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = body
    mock_resp.raise_for_status = MagicMock()
    return mock_resp


class TestLLMProviderChat:
    def _make_provider(self) -> LLMProvider:
        return LLMProvider(model="gpt-4o-mini", api_key="sk-test-key", max_retries=1)

    def test_chat_sends_correct_payload(self):
        provider = self._make_provider()
        fake_response_body = _make_text_response("42")

        with patch("httpx.Client") as MockClient:
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(200, fake_response_body)

            messages = [{"role": "user", "content": "What is 6x7?"}]
            result = provider.chat(messages, temperature=0.5, max_tokens=512)

        mock_client_instance.post.assert_called_once()
        call_kwargs = mock_client_instance.post.call_args

        # URL should end with /chat/completions
        url_arg = call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs.get("url", "")
        assert url_arg.endswith("/chat/completions")

        payload = call_kwargs.kwargs.get("json", {})
        assert payload["model"] == "gpt-4o-mini"
        assert payload["messages"] == messages
        assert payload["temperature"] == 0.5
        assert payload["max_tokens"] == 512

    def test_chat_returns_llm_response(self):
        provider = self._make_provider()

        with patch("httpx.Client") as MockClient:
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(
                200, _make_text_response("hello")
            )

            result = provider.chat([{"role": "user", "content": "hi"}])

        assert isinstance(result, LLMResponse)
        assert result.content == "hello"

    def test_chat_includes_tools_when_provided(self):
        provider = self._make_provider()
        tools = [{"type": "function", "function": {"name": "noop", "parameters": {}}}]

        with patch("httpx.Client") as MockClient:
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(
                200, _make_text_response("ok")
            )

            provider.chat([{"role": "user", "content": "go"}], tools=tools)

        payload = mock_client_instance.post.call_args.kwargs.get("json", {})
        assert payload["tools"] == tools

    def test_chat_omits_tools_key_when_none(self):
        provider = self._make_provider()

        with patch("httpx.Client") as MockClient:
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(
                200, _make_text_response("ok")
            )

            provider.chat([{"role": "user", "content": "go"}], tools=None)

        payload = mock_client_instance.post.call_args.kwargs.get("json", {})
        assert "tools" not in payload

    def test_chat_raises_runtime_error_on_401(self):
        provider = self._make_provider()

        with patch("httpx.Client") as MockClient:
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(
                401, {"error": {"message": "Unauthorized"}}
            )

            with pytest.raises(RuntimeError):
                provider.chat([{"role": "user", "content": "hi"}])

    def test_chat_raises_runtime_error_on_400(self):
        provider = self._make_provider()

        with patch("httpx.Client") as MockClient:
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(
                400, {"error": {"message": "Bad request"}}
            )

            with pytest.raises(RuntimeError):
                provider.chat([{"role": "user", "content": "hi"}])

    def test_chat_raises_runtime_error_after_all_retries_on_429(self):
        provider = LLMProvider(model="gpt-4o-mini", api_key="sk-test-key", max_retries=2)

        with patch("httpx.Client") as MockClient, patch("time.sleep"):
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            mock_client_instance.post.return_value = _mock_httpx_response(
                429, {"error": {"message": "Rate limited"}}
            )

            with pytest.raises(RuntimeError):
                provider.chat([{"role": "user", "content": "hi"}])

        # Should have been called max_retries times
        assert mock_client_instance.post.call_count == 2

    def test_chat_retries_on_500_then_succeeds(self):
        provider = LLMProvider(model="gpt-4o-mini", api_key="sk-test-key", max_retries=3)

        with patch("httpx.Client") as MockClient, patch("time.sleep"):
            mock_client_instance = MagicMock()
            MockClient.return_value.__enter__ = MagicMock(return_value=mock_client_instance)
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            # First call: 500, second call: 200
            mock_client_instance.post.side_effect = [
                _mock_httpx_response(500, {"error": "server error"}),
                _mock_httpx_response(200, _make_text_response("recovered")),
            ]

            result = provider.chat([{"role": "user", "content": "hi"}])

        assert result.content == "recovered"
        assert mock_client_instance.post.call_count == 2


# ---------------------------------------------------------------------------
# Tests: context manager
# ---------------------------------------------------------------------------

class TestLLMProviderContextManager:
    def test_context_manager_returns_provider(self):
        provider = LLMProvider(model="gpt-4o", api_key="sk-key")
        with provider as p:
            assert p is provider

    def test_close_does_not_raise(self):
        provider = LLMProvider(model="gpt-4o", api_key="sk-key")
        provider.close()  # must not raise
