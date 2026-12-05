"""Terminus provider: answer generation on a local llama-server.

Selected with BULLETIN_LLM_PROVIDER=terminus. The server is started outside
the backend (eval/terminus1/scripts/serve.sh in WSL2) and speaks the OpenAI
chat-completions API at `terminus_base_url`.

Only GENERATION moves. Everything else is delegated to the OpenRouter
provider, unchanged:

* embeddings — the index was built with bge-m3; a different embedder would
  need a migration and a full re-index (CLAUDE.md), and Terminus has none;
* page reads and attachment extraction — Terminus has no vision input.

So with this provider a student's question and its retrieved context go to a
process on this machine, while the query embedding still goes to OpenRouter
with data_collection deny (applied by the delegate, as always).

Thinking is configured when the server is launched (serve.sh --mode), not per
request. `--reasoning-format deepseek` makes the server return thinking in
`reasoning_content`, which this provider never lets into the answer text.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.providers.base import (
    Completion,
    GenerationParams,
    Message,
    Provider,
    ProviderError,
    ProviderUnsupported,
    Vector,
)
from app.providers.openai_compat import (
    RETRYABLE_STATUS,
    delta_parts,
    iter_sse_chunks,
    retry_after_seconds,
    stream_completion,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

LABEL = "Terminus"
RETRY_BASE_SECONDS = 1.0
RETRY_MAX_SECONDS = 10.0


class TerminusProvider(Provider):
    name = "terminus"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        delegate: Provider | None = None,
        client: httpx.Client | None = None,
    ):
        self.settings = settings or get_settings()
        self._delegate = delegate
        self._client = client
        self._owns_client = client is None
        self._warned_about_models = False

    # ── transport ───────────────────────────────────────────────────────────

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.settings.terminus_base_url.rstrip("/"),
                timeout=httpx.Timeout(
                    connect=5.0,
                    read=self.settings.terminus_timeout_s,
                    write=30.0,
                    pool=10.0,
                ),
                headers={"Content-Type": "application/json"},
            )
        return self._client

    @property
    def delegate(self) -> Provider:
        if self._delegate is None:
            from app.providers.openrouter import OpenRouterProvider

            self._delegate = OpenRouterProvider(self.settings)
        return self._delegate

    @property
    def model_label(self) -> str:
        return self.settings.terminus_model_label or "terminus"

    def close(self) -> None:
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None
        close = getattr(self._delegate, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> TerminusProvider:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _body(self, messages: Sequence[Message], *, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model_label,
            "messages": [m.model_dump() for m in messages],
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def _ignore_models(self, models: Sequence[str] | None) -> None:
        if models and not self._warned_about_models:
            logger.info(
                "terminus provider: ignoring model chain %s; one local model serves "
                "every answer (%s)",
                list(models),
                self.model_label,
            )
            self._warned_about_models = True

    # ── generation ──────────────────────────────────────────────────────────

    def generate(
        self,
        messages: Sequence[Message],
        *,
        stream: bool = False,
        models: Sequence[str] | None = None,
    ) -> Iterator[str]:
        self._ignore_models(models)
        if not stream:
            yield self._generate_once(messages)
            return
        yield from self._generate_stream(messages)

    def _generate_once(self, messages: Sequence[Message]) -> str:
        body = self._body(messages, stream=False)
        attempts = max(1, self.settings.provider_max_retries)
        delay = RETRY_BASE_SECONDS
        for attempt in range(1, attempts + 1):
            try:
                response = self.client.post("/chat/completions", json=body)
            except httpx.RequestError as exc:
                error = ProviderError(f"{LABEL} request failed: {exc}", retryable=True)
            else:
                if response.status_code < 400:
                    return _answer_text(response.json())
                error = ProviderError(
                    f"{LABEL} {response.status_code}: {response.text[:400]}",
                    status=response.status_code,
                    retryable=response.status_code in RETRYABLE_STATUS,
                    retry_after=retry_after_seconds(response),
                )
            if not error.retryable or attempt == attempts:
                raise error
            time.sleep(min(error.retry_after or delay, RETRY_MAX_SECONDS))
            delay *= 2
        raise ProviderError(f"{LABEL}: exhausted {attempts} attempts")  # pragma: no cover

    def _generate_stream(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield answer deltas only; thinking never reaches the client.

        Same rule as the OpenRouter path: retry a failed connection before
        the first token, never after it, because a stream cannot be replayed
        once the phone has shown part of an answer.
        """
        body = self._body(messages, stream=True)
        attempts = max(1, self.settings.provider_max_retries)
        delay = RETRY_BASE_SECONDS
        for attempt in range(1, attempts + 1):
            emitted = False
            try:
                for chunk in iter_sse_chunks(self.client, "/chat/completions", body, label=LABEL):
                    content, _thinking = delta_parts(chunk)
                    if content:
                        emitted = True
                        yield content
                return
            except ProviderError as exc:
                if emitted or not exc.retryable or attempt == attempts:
                    raise
                logger.warning(
                    "terminus stream failed, retrying (%d/%d): %s", attempt, attempts, exc
                )
                time.sleep(min(exc.retry_after or delay, RETRY_MAX_SECONDS))
                delay *= 2

    def complete(
        self,
        messages: Sequence[Message],
        *,
        params: GenerationParams,
        model: str | None = None,
    ) -> Completion:
        """One measured call. `params.reasoning` is recorded, not switched:
        the server's launch mode decides it (see the module docstring)."""
        body = self._body(messages, stream=True)
        if model:
            body["model"] = model
        optional = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "repeat_penalty": params.repeat_penalty,
            "max_tokens": params.max_tokens,
            "seed": params.seed,
        }
        body.update({k: v for k, v in optional.items() if v is not None})

        acc, attempts = stream_completion(
            self.client,
            "/chat/completions",
            body,
            label=LABEL,
            attempts=self.settings.provider_max_retries,
            base_delay=RETRY_BASE_SECONDS,
            max_delay=RETRY_MAX_SECONDS,
        )
        thinking = "".join(acc.reasoning)
        return acc.build(
            request=body,
            fallback_model=body["model"],
            attempts=attempts,
            # llama-server folds thinking into completion_tokens with no
            # breakdown, so count it with the model's own tokenizer.
            reasoning_tokens=self.count_tokens(thinking) if thinking else 0,
            extra={
                "gguf_sha256": self.settings.terminus_gguf_sha256 or None,
                "reasoning_requested": params.reasoning,
            },
        )

    def count_tokens(self, text: str) -> int | None:
        """Token count by the served model's tokenizer (llama-server /tokenize)."""
        root = self.settings.terminus_base_url.rstrip("/").removesuffix("/v1")
        try:
            response = self.client.post(f"{root}/tokenize", json={"content": text})
            response.raise_for_status()
            return len(response.json().get("tokens", []))
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("terminus /tokenize failed; reasoning tokens unknown: %s", exc)
            return None

    # ── everything that is not generation ───────────────────────────────────

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return self.delegate.embed(texts)

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        raise ProviderUnsupported(
            "The terminus provider does not rerank; PRD 6 allows skipping reranking."
        )

    def read_page_image(self, png_bytes: bytes, *, lang_hint: str = "auto") -> str:
        return self.delegate.read_page_image(png_bytes, lang_hint=lang_hint)

    def extract_structured(self, png_bytes: bytes, schema: type[T], *, prompt: str) -> T:
        return self.delegate.extract_structured(png_bytes, schema, prompt=prompt)


def _answer_text(data: dict[str, Any]) -> str:
    try:
        content = data["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(f"unexpected {LABEL} response shape: {exc}") from exc
    return content or ""
