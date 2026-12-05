"""Route answer generation to a local Terminus server when the picker asks for one.

Eval-only (branch eval/terminus1): lets the model picker offer local
pre-release models next to the OpenRouter ones. A picker choice whose id is
`terminus:<variant>` (e.g. `terminus:q8`) is answered by the llama-server at
`terminus_variant_urls[<variant>]`. Every other model id, and every
non-generation call (embeddings, vision, extraction), goes to OpenRouter
exactly as before.

If the local server fails before it has produced any text, the answer falls
back to the OpenRouter models later in the chain, so a stopped server degrades
to the default model instead of an error. The fallback is logged.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from typing import TypeVar

from pydantic import BaseModel

from app.config import Settings
from app.providers.base import (
    Completion,
    GenerationParams,
    Message,
    Provider,
    ProviderError,
    Vector,
)

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PREFIX = "terminus:"


def is_local(model_id: str) -> bool:
    return model_id.startswith(PREFIX)


class RoutingProvider(Provider):
    name = "routing"

    def __init__(self, settings: Settings, *, remote: Provider) -> None:
        self.settings = settings
        self.remote = remote
        self._local: dict[str, Provider] = {}

    def local(self, variant: str) -> Provider:
        if variant not in self._local:
            url = self.settings.terminus_variant_urls.get(variant)
            if not url:
                raise ProviderError(f"no terminus_variant_urls entry for {variant!r}")
            from app.providers.terminus import TerminusProvider

            scoped = self.settings.model_copy(
                update={
                    "terminus_base_url": url,
                    "terminus_model_label": f"terminus1-{variant}",
                }
            )
            self._local[variant] = TerminusProvider(scoped, delegate=self.remote)
        return self._local[variant]

    # ── generation: the only routed call ─────────────────────────────────────

    def generate(
        self,
        messages: Sequence[Message],
        *,
        stream: bool = False,
        models: Sequence[str] | None = None,
    ) -> Iterator[str]:
        if not models or not is_local(models[0]):
            yield from self.remote.generate(messages, stream=stream, models=models)
            return
        variant = models[0].removeprefix(PREFIX)
        rest = [m for m in models[1:] if not is_local(m)]
        produced = False
        try:
            for chunk in self.local(variant).generate(messages, stream=stream):
                produced = True
                yield chunk
        except ProviderError as exc:
            if produced or not rest:
                raise
            log.warning(
                "terminus %s failed before any text (%s); falling back to %s", variant, exc, rest[0]
            )
            yield from self.remote.generate(messages, stream=stream, models=rest)

    # ── everything else stays on OpenRouter ──────────────────────────────────

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return self.remote.embed(texts)

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        return self.remote.rerank(query, docs)

    def read_page_image(self, png_bytes: bytes, *, lang_hint: str = "auto") -> str:
        return self.remote.read_page_image(png_bytes, lang_hint=lang_hint)

    def extract_structured(self, png_bytes: bytes, schema: type[T], *, prompt: str) -> T:
        return self.remote.extract_structured(png_bytes, schema, prompt=prompt)

    def complete(self, messages: Sequence[Message], params: GenerationParams) -> Completion:
        return self.remote.complete(messages, params)

    def close(self) -> None:
        for p in self._local.values():
            close = getattr(p, "close", None)
            if close:
                close()
        close = getattr(self.remote, "close", None)
        if close:
            close()
