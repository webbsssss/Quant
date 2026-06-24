"""
Multi-provider LLM routing with graceful fallback.

All providers speak HTTP (via ``requests``, already a dependency), so there are
no new hard dependencies and the module imports cleanly offline. Each provider
is credential-gated: ``available()`` is False unless its key/endpoint is set, so
with nothing configured the orchestrator reports unavailable and callers fall
back to their deterministic path (e.g. the lexicon sentiment backend).

Scope: this supports the *forward-only* news/sentiment overlay. It is never used
in the leakage-free backtest. When configured, providers transmit prompt text
(public headlines + computed context) to a third party - opt-in via keys only.
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Result of an orchestrated completion."""
    text: str = ""
    provider: str = ""
    ok: bool = False
    error: Optional[str] = None


class LLMProvider(ABC):
    """A single text-completion provider."""
    name: str = "base"

    @abstractmethod
    def available(self) -> bool:
        """True if this provider is configured and usable."""
        ...

    @abstractmethod
    def complete(self, prompt: str, system: Optional[str] = None,
                 max_tokens: int = 512, timeout: float = 30.0) -> str:
        """Return the model's text completion, or raise on failure."""
        ...


class GoogleAIProvider(LLMProvider):
    """Google AI Studio (Gemini) via the generateContent REST endpoint."""
    name = "googleai"

    def __init__(self, model: str = "gemini-1.5-flash", api_key: Optional[str] = None):
        self.model = os.environ.get("GOOGLE_STUDIO_MODEL", model)
        self.api_key = (api_key or os.environ.get("GOOGLE_STUDIO_API_KEY")
                        or os.environ.get("GOOGLE_API_KEY"))

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, prompt, system=None, max_tokens=512, timeout=30.0) -> str:
        import requests
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent?key={self.api_key}")
        parts = ([{"text": system}] if system else []) + [{"text": prompt}]
        body = {"contents": [{"parts": parts}],
                "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.2}}
        r = requests.post(url, json=body, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]


class OpenRouterProvider(LLMProvider):
    """OpenRouter (OpenAI-compatible chat completions)."""
    name = "openrouter"

    def __init__(self, model: str = "google/gemini-flash-1.5", api_key: Optional[str] = None):
        self.model = os.environ.get("OPENROUTER_MODEL", model)
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, prompt, system=None, max_tokens=512, timeout=30.0) -> str:
        import requests
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": msgs,
                  "max_tokens": max_tokens, "temperature": 0.2},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class LMStudioProvider(LLMProvider):
    """Local LM Studio / any OpenAI-compatible server (no API key)."""
    name = "lmstudio"

    def __init__(self, base_url: Optional[str] = None, model: str = "local-model"):
        self.base_url = (base_url or os.environ.get("LMSTUDIO_BASE_URL") or "").rstrip("/")
        self.model = os.environ.get("LMSTUDIO_MODEL", model)

    def available(self) -> bool:
        return bool(self.base_url)

    def complete(self, prompt, system=None, max_tokens=512, timeout=30.0) -> str:
        import requests
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        r = requests.post(
            f"{self.base_url}/chat/completions",
            json={"model": self.model, "messages": msgs,
                  "max_tokens": max_tokens, "temperature": 0.2},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class ProviderOrchestrator:
    """Try providers in order, falling back on failure; retry each briefly."""

    def __init__(self, providers: List[LLMProvider], retries: int = 2, backoff: float = 0.5):
        self.providers = providers
        self.retries = max(1, retries)
        self.backoff = backoff

    def available(self) -> bool:
        return any(p.available() for p in self.providers)

    def active_providers(self) -> List[str]:
        return [p.name for p in self.providers if p.available()]

    def complete(self, prompt: str, system: Optional[str] = None, max_tokens: int = 512,
                 timeout: float = 30.0, sleep: Callable[[float], None] = time.sleep) -> LLMResponse:
        """Return the first successful completion across the provider chain."""
        last_err = None
        for p in self.providers:
            if not p.available():
                continue
            for attempt in range(self.retries):
                try:
                    text = p.complete(prompt, system=system, max_tokens=max_tokens,
                                      timeout=timeout)
                    if text and text.strip():
                        return LLMResponse(text=text.strip(), provider=p.name, ok=True)
                    last_err = f"{p.name}: empty response"
                except Exception as e:  # noqa: BLE001 - any provider error -> fall back
                    last_err = f"{p.name}: {e}"
                    logger.warning(f"[ai] {p.name} attempt {attempt + 1} failed: {e}")
                if attempt < self.retries - 1:
                    sleep(self.backoff * (attempt + 1))
        return LLMResponse(ok=False, error=last_err or "no provider configured")

    @classmethod
    def from_env(cls, **kwargs) -> "ProviderOrchestrator":
        """Default chain: Google AI -> OpenRouter -> LM Studio (each key-gated)."""
        return cls([GoogleAIProvider(), OpenRouterProvider(), LMStudioProvider()], **kwargs)
