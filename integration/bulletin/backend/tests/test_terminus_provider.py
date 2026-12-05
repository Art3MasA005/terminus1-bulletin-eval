"""Terminus provider: generation on a local llama-server, everything else delegated.

What must never break, and would break silently:

* thinking (`reasoning_content`) leaking into the answer a student reads;
* embeddings moving off the bge-m3 index's embedder (a wrong-space query
  vector retrieves garbage with no error anywhere);
* the default backend changing because the new one exists;
* a measured call (`complete`) quietly using a different model or dropping
  the settings it was asked to send.
"""

from __future__ import annotations

import json
import os

import httpx
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.providers.base import (
    GenerationParams,
    Message,
    Provider,
    ProviderError,
    ProviderUnsupported,
)
from app.providers.factory import build_provider, generation_backend
from app.providers.openrouter import OpenRouterProvider
from app.providers.terminus import TerminusProvider

BASE = "http://terminus.test/v1"


def make_settings(**overrides) -> Settings:
    base = {
        "openrouter_api_key": "sk-or-v1-fake-key-for-tests-only",
        "generation_model": "test/gen",
        "embedding_model": "test/embed",
        "embedding_dim": 4,
        "llm_provider": "terminus",
        "terminus_base_url": BASE,
        "terminus_model_label": "terminus1-q8",
        "terminus_gguf_sha256": "ab" * 32,
        "provider_max_retries": 3,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def sse_body(*chunks: dict) -> bytes:
    lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]", ""]
    return "\n".join(lines).encode()


def chunk(content: str = "", reasoning: str = "", finish: str | None = None, **extra) -> dict:
    delta: dict = {}
    if content:
        delta["content"] = content
    if reasoning:
        delta["reasoning_content"] = reasoning
    data = {"model": "terminus1-q8", "choices": [{"delta": delta, "finish_reason": finish}]}
    data.update(extra)
    return data


class FakeServer:
    """A scripted llama-server: records request bodies, replays responses."""

    def __init__(self, responses: list[httpx.Response | Exception]):
        self.responses = list(responses)
        self.requests: list[tuple[str, dict]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.url.path, body))
        if request.url.path.endswith("/tokenize"):
            words = body.get("content", "").split()
            return httpx.Response(200, json={"tokens": list(range(len(words)))})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), base_url=BASE)

    @property
    def chat_bodies(self) -> list[dict]:
        return [b for path, b in self.requests if path.endswith("/chat/completions")]


class RecordingDelegate(Provider):
    name = "delegate"

    def __init__(self):
        self.calls: list[str] = []

    def embed(self, texts):
        self.calls.append("embed")
        return [[0.0] * 4 for _ in texts]

    def rerank(self, query, docs):  # pragma: no cover - never reached
        raise AssertionError("rerank must not be delegated")

    def generate(self, messages, *, stream=False, models=None):  # pragma: no cover
        raise AssertionError("generation must not be delegated")

    def read_page_image(self, png_bytes, *, lang_hint="auto"):
        self.calls.append("read_page_image")
        return "page"

    def extract_structured(self, png_bytes, schema, *, prompt):
        self.calls.append("extract_structured")
        return schema()


def provider_with(server: FakeServer, **overrides) -> TerminusProvider:
    return TerminusProvider(
        make_settings(**overrides), delegate=RecordingDelegate(), client=server.client()
    )


MESSAGES = [Message(role="system", content="sys"), Message(role="user", content="When?")]


# ── the answer a student reads ──────────────────────────────────────────────


def test_streamed_answer_never_contains_thinking() -> None:
    server = FakeServer(
        [
            httpx.Response(
                200,
                content=sse_body(
                    chunk(reasoning="Let me think about the date. "),
                    chunk(content="5 September"),
                    chunk(content=" 2026 [1]", finish="stop"),
                ),
            )
        ]
    )
    out = "".join(provider_with(server).generate(MESSAGES, stream=True))
    assert out == "5 September 2026 [1]"
    assert "think" not in out


def test_non_streaming_answer_uses_content_only() -> None:
    server = FakeServer(
        [
            httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Answer [1]", "reasoning_content": "hidden"}}
                    ]
                },
            )
        ]
    )
    assert list(provider_with(server).generate(MESSAGES)) == ["Answer [1]"]


def test_generate_sends_messages_and_the_served_alias() -> None:
    server = FakeServer([httpx.Response(200, content=sse_body(chunk(content="ok", finish="stop")))])
    list(provider_with(server).generate(MESSAGES, stream=True, models=["qwen/x", "google/y"]))
    body = server.chat_bodies[0]
    assert body["model"] == "terminus1-q8"
    assert body["messages"] == [m.model_dump() for m in MESSAGES]
    assert body["stream"] is True


def test_a_refused_connection_is_retried_before_the_first_token(monkeypatch) -> None:
    monkeypatch.setattr("app.providers.terminus.time.sleep", lambda s: None)
    server = FakeServer(
        [
            httpx.ConnectError("server still loading"),
            httpx.Response(200, content=sse_body(chunk(content="ok", finish="stop"))),
        ]
    )
    assert "".join(provider_with(server).generate(MESSAGES, stream=True)) == "ok"


def test_retries_stop_at_the_configured_attempts(monkeypatch) -> None:
    monkeypatch.setattr("app.providers.terminus.time.sleep", lambda s: None)
    server = FakeServer([httpx.ConnectError("down")] * 3)
    with pytest.raises(ProviderError) as info:
        list(provider_with(server, provider_max_retries=3).generate(MESSAGES, stream=True))
    assert info.value.retryable
    assert len(server.chat_bodies) == 3


def test_a_client_error_is_not_retried(monkeypatch) -> None:
    monkeypatch.setattr("app.providers.terminus.time.sleep", lambda s: None)
    server = FakeServer([httpx.Response(400, json={"error": "context too long"})])
    with pytest.raises(ProviderError) as info:
        list(provider_with(server).generate(MESSAGES, stream=True))
    assert info.value.status == 400
    assert not info.value.retryable
    assert len(server.chat_bodies) == 1


# ── what does NOT move to the local model ───────────────────────────────────


def test_embeddings_and_vision_are_delegated() -> None:
    delegate = RecordingDelegate()
    provider = TerminusProvider(make_settings(), delegate=delegate, client=FakeServer([]).client())

    class Schema(BaseModel):
        pass

    provider.embed(["q"])
    provider.read_page_image(b"png")
    provider.extract_structured(b"png", Schema, prompt="p")
    assert delegate.calls == ["embed", "read_page_image", "extract_structured"]


def test_rerank_is_unsupported() -> None:
    provider = provider_with(FakeServer([]))
    with pytest.raises(ProviderUnsupported):
        provider.rerank("q", ["d"])


# ── measured calls (evaluation) ─────────────────────────────────────────────


def test_complete_sends_the_requested_settings_and_separates_thinking() -> None:
    server = FakeServer(
        [
            httpx.Response(
                200,
                content=sse_body(
                    chunk(reasoning="two plus two "),
                    chunk(reasoning="is four"),
                    chunk(content="4", finish="stop"),
                    {
                        "model": "terminus1-q8",
                        "choices": [],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 9},
                        "timings": {"prompt_ms": 5.0, "predicted_ms": 40.0},
                    },
                ),
            )
        ]
    )
    params = GenerationParams(
        temperature=0.0,
        top_p=0.95,
        top_k=0,
        repeat_penalty=1.0,
        max_tokens=256,
        seed=7,
        reasoning="on",
    )
    result = provider_with(server).complete(MESSAGES, params=params)

    body = server.chat_bodies[0]
    assert body["temperature"] == 0.0
    assert body["top_p"] == 0.95
    assert body["top_k"] == 0
    assert body["repeat_penalty"] == 1.0
    assert body["max_tokens"] == 256
    assert body["seed"] == 7
    assert body["stream_options"] == {"include_usage": True}

    assert result.text == "4"
    assert result.reasoning_text == "two plus two is four"
    assert result.reasoning_tokens == 5  # counted by /tokenize, not guessed
    assert result.finish_reason == "stop"
    assert result.prompt_tokens == 12 and result.completion_tokens == 9
    assert result.extra["timings"]["predicted_ms"] == 40.0
    assert result.extra["gguf_sha256"] == "ab" * 32
    assert result.extra["reasoning_requested"] == "on"
    assert result.ttft_s is not None and result.first_answer_token_s is not None
    assert result.ttft_s <= result.first_answer_token_s <= result.total_s
    assert result.request == body


def test_complete_omits_settings_that_were_not_given() -> None:
    server = FakeServer([httpx.Response(200, content=sse_body(chunk(content="x", finish="stop")))])
    result = provider_with(server).complete(MESSAGES, params=GenerationParams())
    body = server.chat_bodies[0]
    for key in ("temperature", "top_p", "top_k", "repeat_penalty", "max_tokens", "seed"):
        assert key not in body
    assert result.reasoning_tokens == 0


def test_complete_reports_the_token_cap() -> None:
    server = FakeServer(
        [httpx.Response(200, content=sse_body(chunk(content="a a a", finish="length")))]
    )
    result = provider_with(server).complete(MESSAGES, params=GenerationParams(max_tokens=3))
    assert result.finish_reason == "length"


def test_complete_records_attempts_after_a_retry(monkeypatch) -> None:
    monkeypatch.setattr("app.providers.openai_compat.time.sleep", lambda s: None)
    server = FakeServer(
        [
            httpx.Response(503, text="loading model"),
            httpx.Response(200, content=sse_body(chunk(content="ok", finish="stop"))),
        ]
    )
    result = provider_with(server).complete(MESSAGES, params=GenerationParams())
    assert result.text == "ok"
    assert result.attempts == 2


# ── selection ───────────────────────────────────────────────────────────────


def test_default_backend_is_still_openrouter() -> None:
    settings = Settings(_env_file=None, openrouter_api_key="k", generation_model="test/gen")
    assert settings.llm_provider == "openrouter"
    provider = build_provider(settings)
    assert isinstance(provider, OpenRouterProvider)
    assert generation_backend(settings) == "test/gen"


def test_terminus_backend_is_selected_by_config() -> None:
    settings = make_settings()
    provider = build_provider(settings)
    assert isinstance(provider, TerminusProvider)
    assert isinstance(provider.delegate, OpenRouterProvider)
    assert generation_backend(settings) == "terminus:terminus1-q8"


def test_an_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, llm_provider="ollama")


# ── live check, opt-in ──────────────────────────────────────────────────────


@pytest.mark.skipif(
    not os.environ.get("TERMINUS_LIVE_URL"),
    reason="set TERMINUS_LIVE_URL (e.g. http://localhost:8080/v1) with serve.sh running",
)
def test_live_server_answers_and_keeps_thinking_out() -> None:
    settings = make_settings(terminus_base_url=os.environ["TERMINUS_LIVE_URL"])
    with TerminusProvider(settings, delegate=RecordingDelegate()) as provider:
        result = provider.complete(
            [Message(role="user", content="Reply with the single word: ready")],
            params=GenerationParams(temperature=0.0, max_tokens=32),
        )
    assert result.text.strip()
    assert result.finish_reason in {"stop", "length"}
