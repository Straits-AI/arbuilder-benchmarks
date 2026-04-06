from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class LLMResponse:
    """Parsed response from an OpenAI-compatible chat completion."""

    content: str | None
    tool_calls: list[dict]
    usage: dict
    raw: dict

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_done(self) -> bool:
        """True when the model produced text and made no further tool calls."""
        return not self.has_tool_calls and self.content is not None

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_api_response(cls, data: dict) -> LLMResponse:
        """Parse an OpenAI chat completion dict into an LLMResponse."""
        message: dict = data["choices"][0]["message"]

        content: str | None = message.get("content")

        raw_tool_calls: list[dict] | None = message.get("tool_calls") or []
        tool_calls: list[dict] = []
        for tc in raw_tool_calls:
            fn = tc.get("function", {})
            args_raw = fn.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(
                {
                    "name": fn.get("name", ""),
                    "args": args,
                    "id": tc.get("id", ""),
                }
            )

        usage: dict = data.get("usage", {})

        return cls(content=content, tool_calls=tool_calls, usage=usage, raw=data)


class LLMProvider:
    """Thin wrapper around an OpenRouter (OpenAI-compatible) chat completions endpoint."""

    _RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
    _FATAL_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403})

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Send a chat completion request, retrying on transient errors."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            payload["tools"] = tools

        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            with httpx.Client(timeout=300.0) as client:
                response = client.post(url, json=payload, headers=headers)

            status = response.status_code

            if status == 200:
                return LLMResponse.from_api_response(response.json())

            if status in self._FATAL_STATUS_CODES:
                raise RuntimeError(
                    f"Non-retryable error from API (HTTP {status}): {response.json()}"
                )

            if status in self._RETRYABLE_STATUS_CODES:
                wait = 2 ** attempt  # exponential backoff: 1s, 2s, 4s, …
                last_error = RuntimeError(
                    f"Retryable error from API (HTTP {status}), attempt {attempt + 1}/{self.max_retries}"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                continue

            # Unexpected status code — treat as fatal
            raise RuntimeError(f"Unexpected status code {status}: {response.json()}")

        raise RuntimeError(
            f"All {self.max_retries} retries exhausted. Last error: {last_error}"
        )

    def close(self) -> None:
        """No-op: httpx.Client is used as a context manager per request."""

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> LLMProvider:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
