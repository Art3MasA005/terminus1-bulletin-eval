"""Streaming chat completions over the OpenAI wire format.

OpenRouter and llama-server both speak it, so `complete()` on either backend
measures the same things the same way: one parser, one clock, one definition
of "first token". If the two backends were measured by different code, a
latency gap between them could be an artefact of the measuring.

Thinking arrives in a different delta field per backend: llama-server with
`--reasoning-format deepseek` sends `reasoning_content`, OpenRouter sends
`reasoning`. Both are collected into `reasoning_text` and never into the
answer.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from app.providers.base import Completion, ProviderError

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def iter_sse_chunks(
    client: httpx.Client, path: str, body: dict[str, Any], *, label: str
) -> Iterator[dict[str, Any]]:
    """Yield each parsed JSON chunk of one streaming request.

    Raises ProviderError for an HTTP error status, a transport failure, or an
    error object inside the stream. Retryability follows the status code;
    a transport failure is always retryable.
    """
    try:
        with client.stream("POST", path, json=body) as response:
            if response.status_code >= 400:
                response.read()
                raise ProviderError(
                    f"{label} {response.status_code}: {response.text[:400]}",
                    status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUS,
                    retry_after=retry_after_seconds(response),
                )
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    return
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk, dict) and chunk.get("error"):
                    raise ProviderError(f"{label} stream error: {chunk['error']}")
                yield chunk
    except httpx.RequestError as exc:
        raise ProviderError(f"{label} stream failed: {exc}", retryable=True) from exc


def delta_parts(chunk: dict[str, Any]) -> tuple[str, str]:
    """(answer text, thinking text) carried by one chunk."""
    choices = chunk.get("choices") or [{}]
    delta = choices[0].get("delta") or {}
    content = delta.get("content") or ""
    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
    return content, reasoning


class CompletionAccumulator:
    """Folds a stream of chunks into one Completion, timing as it goes."""

    def __init__(self, *, started: float, clock: Callable[[], float] = time.perf_counter):
        self.started = started
        self.clock = clock
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.model = ""
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] = {}
        self.timings: dict[str, Any] = {}
        self.ttft_s: float | None = None
        self.first_answer_token_s: float | None = None

    def feed(self, chunk: dict[str, Any]) -> None:
        now = self.clock() - self.started
        self.model = chunk.get("model") or self.model
        content, reasoning = delta_parts(chunk)
        if (content or reasoning) and self.ttft_s is None:
            self.ttft_s = now
        if content and self.first_answer_token_s is None:
            self.first_answer_token_s = now
        if content:
            self.text.append(content)
        if reasoning:
            self.reasoning.append(reasoning)
        choices = chunk.get("choices") or []
        if choices and choices[0].get("finish_reason"):
            self.finish_reason = choices[0]["finish_reason"]
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        if chunk.get("timings"):
            self.timings = chunk["timings"]

    def build(
        self,
        *,
        request: dict[str, Any],
        fallback_model: str,
        attempts: int,
        reasoning_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Completion:
        usage = self.usage
        details = usage.get("completion_tokens_details") or {}
        counted = details.get("reasoning_tokens")
        merged_extra = dict(extra or {})
        if self.timings:
            merged_extra["timings"] = self.timings
        if "cost" in usage:
            merged_extra["cost_usd"] = usage["cost"]
        return Completion(
            text="".join(self.text),
            reasoning_text="".join(self.reasoning),
            model=self.model or fallback_model,
            finish_reason=self.finish_reason,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=counted if counted is not None else reasoning_tokens,
            ttft_s=self.ttft_s,
            first_answer_token_s=self.first_answer_token_s,
            total_s=self.clock() - self.started,
            attempts=attempts,
            request=request,
            usage=usage,
            extra=merged_extra,
        )


def stream_completion(
    client: httpx.Client,
    path: str,
    body: dict[str, Any],
    *,
    label: str,
    attempts: int,
    sleep: Callable[[float], None] | None = None,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    clock: Callable[[], float] | None = None,
) -> tuple[CompletionAccumulator, int]:
    """Run one measured request, retrying transient failures from scratch.

    A retry restarts the clock: the recorded latency is that of the attempt
    that succeeded, and the attempt count is recorded beside it so a slow
    result after retries is never mistaken for a slow model.
    """
    clock = clock or time.perf_counter
    delay = base_delay
    attempts = max(1, attempts)
    for attempt in range(1, attempts + 1):
        acc = CompletionAccumulator(started=clock(), clock=clock)
        try:
            for chunk in iter_sse_chunks(client, path, body, label=label):
                acc.feed(chunk)
            return acc, attempt
        except ProviderError as exc:
            if not exc.retryable or attempt == attempts:
                raise
            (sleep or time.sleep)(min(exc.retry_after or delay, max_delay))
            delay *= 2
    raise ProviderError(f"{label}: exhausted {attempts} attempts")  # pragma: no cover
