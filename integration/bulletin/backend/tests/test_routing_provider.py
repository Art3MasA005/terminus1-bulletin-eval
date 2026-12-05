"""The picker can route one answer to a local Terminus server (eval branch)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest

from app.config import Settings
from app.providers.base import Message, Provider, ProviderError
from app.providers.factory import build_provider
from app.providers.routing import RoutingProvider


class _Fake(Provider):
    name = "fake"

    def __init__(self, text: str = "", fail: bool = False) -> None:
        self.text, self.fail, self.calls = text, fail, []

    def generate(self, messages, *, stream=False, models=None) -> Iterator[str]:
        self.calls.append(list(models) if models else None)
        if self.fail:
            raise ProviderError("down", retryable=True)
        yield self.text

    def embed(self, texts: Sequence[str]):
        return [[0.0] for _ in texts]

    def rerank(self, query, docs):
        return [0.0 for _ in docs]

    def read_page_image(self, png_bytes, *, lang_hint="auto"):
        return ""

    def extract_structured(self, png_bytes, schema, *, prompt):
        raise NotImplementedError


MSG = [Message(role="user", content="q")]


def _router(local: _Fake) -> tuple[RoutingProvider, _Fake]:
    remote = _Fake("remote answer")
    r = RoutingProvider(Settings(terminus_variant_urls={"q8": "http://x/v1"}), remote=remote)
    r._local["q8"] = local
    return r, remote


def test_local_choice_goes_to_terminus_and_others_to_openrouter():
    r, remote = _router(_Fake("local answer"))
    assert "".join(r.generate(MSG, models=["terminus:q8", "google/gemma"])) == "local answer"
    assert remote.calls == []
    assert "".join(r.generate(MSG, models=["qwen/qwen3.7-flash"])) == "remote answer"
    assert remote.calls == [["qwen/qwen3.7-flash"]]


def test_local_failure_before_text_falls_back_to_the_rest_of_the_chain():
    r, remote = _router(_Fake(fail=True))
    out = "".join(r.generate(MSG, models=["terminus:q8", "terminus:q4", "google/gemma"]))
    assert out == "remote answer"
    assert remote.calls == [["google/gemma"]]  # other local ids are not sent to OpenRouter


def test_local_failure_with_no_remote_fallback_raises():
    r, _ = _router(_Fake(fail=True))
    with pytest.raises(ProviderError):
        "".join(r.generate(MSG, models=["terminus:q8"]))


def test_factory_routes_only_when_variants_are_configured():
    assert build_provider(Settings(_env_file=None, llm_provider="openrouter")).name == "openrouter"
    assert (
        build_provider(Settings(_env_file=None, terminus_variant_urls={"q8": "http://x/v1"})).name
        == "routing"
    )
