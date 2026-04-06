from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Parsed response from an OpenAI-compatible chat completion."""

    content: str | None
    tool_calls: list[dict]
    usage: dict
    raw: dict
    finish_reason: str = "stop"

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
        finish_reason: str = data["choices"][0].get("finish_reason", "stop")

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

        return cls(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            raw=data,
            finish_reason=finish_reason,
        )

    @classmethod
    def from_stream_parts(
        cls,
        content: str | None,
        tool_calls_raw: dict[int, dict],
        finish_reason: str,
        usage: dict,
    ) -> LLMResponse:
        """Assemble an LLMResponse from accumulated streaming deltas."""
        tool_calls: list[dict] = []
        for _idx in sorted(tool_calls_raw):
            tc = tool_calls_raw[_idx]
            args_str = tc.get("arguments", "")
            try:
                args = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({
                "name": tc.get("name", ""),
                "args": args,
                "id": tc.get("id", ""),
            })

        return cls(
            content=content if content else None,
            tool_calls=tool_calls,
            usage=usage,
            raw={},
            finish_reason=finish_reason,
        )


class LLMProvider:
    """OpenRouter (OpenAI-compatible) provider with streaming and truncation handling."""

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
        """Send a streaming chat completion request.

        - Streams response to avoid timeout on slow models.
        - Retries on transient HTTP errors with exponential backoff.
        - On truncation (finish_reason="length"), retries with 1.5x max_tokens.
        """
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        current_max_tokens = max_tokens
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": current_max_tokens,
                "stream": True,
            }
            if tools is not None:
                payload["tools"] = tools

            try:
                response = self._stream_request(url, headers, payload)

                # Handle truncation — retry with more tokens
                if response.finish_reason == "length":
                    old_tokens = current_max_tokens
                    current_max_tokens = min(int(current_max_tokens * 1.5), 32000)
                    logger.warning(
                        "Truncated (attempt %d/%d). Escalating max_tokens: %d -> %d",
                        attempt + 1,
                        self.max_retries,
                        old_tokens,
                        current_max_tokens,
                    )
                    # On last attempt, return truncated response rather than fail
                    if attempt == self.max_retries - 1:
                        logger.warning("Using truncated response on final attempt")
                        return response
                    continue

                return response

            except _RetryableError as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    "Retryable error (attempt %d/%d): %s. Waiting %ds...",
                    attempt + 1,
                    self.max_retries,
                    e,
                    wait,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                continue

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    "Network error (attempt %d/%d): %s. Waiting %ds...",
                    attempt + 1,
                    self.max_retries,
                    e,
                    wait,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                continue

        raise RuntimeError(
            f"All {self.max_retries} retries exhausted. Last error: {last_error}"
        )

    def _stream_request(
        self,
        url: str,
        headers: dict,
        payload: dict,
    ) -> LLMResponse:
        """Execute a streaming request and assemble the response.

        Uses a long connect timeout (30s) and per-chunk read timeout (120s).
        Since we read chunk-by-chunk, a slow model that streams steadily
        will never time out.
        """
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)

        # Accumulated state
        content_parts: list[str] = []
        tool_calls_raw: dict[int, dict] = {}  # index -> {id, name, arguments}
        finish_reason = "stop"
        usage: dict = {}

        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", url, json=payload, headers=headers) as stream:
                # Check for HTTP errors before reading body
                if stream.status_code in self._FATAL_STATUS_CODES:
                    body = stream.read().decode()
                    raise RuntimeError(
                        f"Non-retryable error from API (HTTP {stream.status_code}): {body[:500]}"
                    )
                if stream.status_code in self._RETRYABLE_STATUS_CODES:
                    raise _RetryableError(
                        f"HTTP {stream.status_code}"
                    )
                if stream.status_code != 200:
                    body = stream.read().decode()
                    raise RuntimeError(
                        f"Unexpected status {stream.status_code}: {body[:500]}"
                    )

                # Parse SSE stream
                for line in stream.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue

                    data_str = line[6:]  # strip "data: " prefix
                    if data_str.strip() == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    # Extract usage if present (some providers send it in the last chunk)
                    if "usage" in chunk and chunk["usage"]:
                        usage = chunk["usage"]

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue

                    choice = choices[0]
                    delta = choice.get("delta", {})

                    # Finish reason
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                    # Content delta
                    if delta.get("content"):
                        content_parts.append(delta["content"])

                    # Tool call deltas
                    for tc_delta in delta.get("tool_calls", []):
                        idx = tc_delta.get("index", 0)
                        if idx not in tool_calls_raw:
                            tool_calls_raw[idx] = {
                                "id": "",
                                "name": "",
                                "arguments": "",
                            }
                        tc = tool_calls_raw[idx]
                        if tc_delta.get("id"):
                            tc["id"] = tc_delta["id"]
                        fn = tc_delta.get("function", {})
                        if fn.get("name"):
                            tc["name"] = fn["name"]
                        if fn.get("arguments"):
                            tc["arguments"] += fn["arguments"]

        content = "".join(content_parts) if content_parts else None
        return LLMResponse.from_stream_parts(
            content=content,
            tool_calls_raw=tool_calls_raw,
            finish_reason=finish_reason,
            usage=usage,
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


class _RetryableError(Exception):
    """Internal: signals a retryable HTTP error from streaming."""
