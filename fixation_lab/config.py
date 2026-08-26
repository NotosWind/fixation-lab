"""Settings, read once from the environment.

Replaying committed runs needs no configuration at all; everything here matters
only when recording against a live provider.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

_PROVIDER_DEFAULTS = {
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "deepseek-chat", "https://api.deepseek.com"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-sonnet-5", None),
}


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    api_key: str | None
    base_url: str | None
    temperature: float
    qdrant_url: str | None
    collection: str


def load_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "deepseek").strip().lower()
    if provider not in _PROVIDER_DEFAULTS:
        raise ValueError(
            f"unknown LLM_PROVIDER {provider!r}; expected one of {sorted(_PROVIDER_DEFAULTS)}"
        )
    key_var, model_var, default_model, base_url = _PROVIDER_DEFAULTS[provider]
    return Settings(
        provider=provider,
        model=os.getenv(model_var) or default_model,
        api_key=os.getenv(key_var) or None,
        base_url=base_url,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
        # An empty QDRANT_URL is meaningful: it selects the in-process store.
        qdrant_url=os.getenv("QDRANT_URL") or None,
        collection=os.getenv("QDRANT_COLLECTION", "debrief_facts"),
    )
