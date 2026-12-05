"""Build the provider the configuration asks for.

One place decides which backend answers questions, so the API and the tools
cannot disagree about it. Ingestion tools that need vision keep constructing
OpenRouterProvider directly: page reads never move to a local text model.
"""

from __future__ import annotations

from app.config import Settings
from app.providers.base import Provider


def build_provider(settings: Settings) -> Provider:
    from app.providers.openrouter import OpenRouterProvider

    if settings.llm_provider == "terminus":
        from app.providers.terminus import TerminusProvider

        return TerminusProvider(settings, delegate=OpenRouterProvider(settings))
    if settings.terminus_variant_urls:
        from app.providers.routing import RoutingProvider

        return RoutingProvider(settings, remote=OpenRouterProvider(settings))
    return OpenRouterProvider(settings)


def generation_backend(settings: Settings) -> str | None:
    """What answers questions, for /health and logs. Never a path or a key.

    For OpenRouter this is the configured model id (None when unset), exactly
    what /health reported before the terminus backend existed.
    """
    if settings.llm_provider == "terminus":
        return f"terminus:{settings.terminus_model_label or 'unlabelled'}"
    return settings.generation_model or None
