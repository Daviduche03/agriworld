"""Multi-provider LLM inference client for AgriWorld data curation.

Unified interface over many free/cheap providers so we can fan out 100k QA
generation + verification across everything available. Pure stdlib + requests,
works both locally and inside a Modal function.

Providers supported (all OpenAI-compatible except gemini/cloudflare):
  - groq       https://api.groq.com/openai/v1
  - openrouter https://openrouter.ai/api/v1
  - nim        https://integrate.api.nvidia.com/v1
  - cerebras   https://api.cerebras.ai/v1
  - sambanova  https://api.sambanova.ai/v1
  - deepinfra  https://api.deepinfra.com/v1/openai
  - together   https://api.together.xyz/v1
  - gemini     https://generativelanguage.googleapis.com/v1beta
  - cloudflare https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/
  - azure      https://<RESOURCE>.openai.azure.com/openai/deployments/<DEPLOY>
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Provider:
    name: str
    api_key: str
    base_url: str = ""
    headers: dict = field(default_factory=dict)
    timeout: int = 120


# --------------------------------------------------------------------------
# Provider spec helpers
# --------------------------------------------------------------------------

def openai_provider(name: str, api_key: str, base_url: str) -> Provider:
    return Provider(
        name=name,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )


def groq(api_key: str) -> Provider:
    return openai_provider("groq", api_key, "https://api.groq.com/openai/v1")


def openrouter(api_key: str) -> Provider:
    return openai_provider("openrouter", api_key, "https://openrouter.ai/api/v1")


def nim(api_key: str) -> Provider:
    return openai_provider("nim", api_key, "https://integrate.api.nvidia.com/v1")


def cerebras(api_key: str) -> Provider:
    return openai_provider("cerebras", api_key, "https://api.cerebras.ai/v1")


def sambanova(api_key: str) -> Provider:
    return openai_provider("sambanova", api_key, "https://api.sambanova.ai/v1")


def deepinfra(api_key: str) -> Provider:
    return openai_provider("deepinfra", api_key, "https://api.deepinfra.com/v1/openai")


def mistral(api_key: str) -> Provider:
    return openai_provider("mistral", api_key, "https://api.mistral.ai/v1")


def together(api_key: str) -> Provider:
    return openai_provider("together", api_key, "https://api.together.xyz/v1")


def azure(api_key: str, endpoint: str, deployment: str, api_version: str = "2024-02-15-preview") -> Provider:
    return openai_provider(
        "azure",
        api_key,
        f"{endpoint.rstrip('/')}/openai/deployments/{deployment}",
    )


def gemini(api_key: str) -> Provider:
    return Provider(
        name="gemini",
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta",
        headers={"Content-Type": "application/json"},
    )


def cloudflare(api_key: str, account_id: str) -> Provider:
    return Provider(
        name="cloudflare",
        api_key=api_key,
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )


# --------------------------------------------------------------------------
# Chat completion
# --------------------------------------------------------------------------

def chat(provider: Provider, model: str, messages: list, *,
         max_tokens: int = 1200, temperature: float = 0.8,
         json_mode: bool = False, extra: Optional[dict] = None) -> str:
    """Send a chat completion and return the assistant text."""
    if provider.name == "gemini":
        return _gemini_chat(provider, model, messages, max_tokens, temperature)
    if provider.name == "cloudflare":
        return _cloudflare_chat(provider, model, messages, max_tokens, temperature)
    return _openai_chat(provider, model, messages, max_tokens, temperature, json_mode, extra)


def _openai_chat(provider, model, messages, max_tokens, temperature, json_mode, extra):
    import requests

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if extra:
        payload.update(extra)

    url = f"{provider.base_url}/chat/completions"
    r = requests.post(url, json=payload, headers=provider.headers, timeout=provider.timeout)
    if r.status_code != 200:
        raise RuntimeError(f"[{provider.name}] HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]


def _gemini_chat(provider, model, messages, max_tokens, temperature):
    import requests

    contents, system = [], None
    for m in messages:
        if m["role"] == "system":
            system = (system + "\n" if system else "") + m["content"]
        else:
            contents.append({"role": m["role"], "parts": [{"text": m["content"]}]})

    payload = {
        "contents": contents,
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    url = f"{provider.base_url}/models/{model}:generateContent"
    r = requests.post(url, json=payload, params={"key": provider.api_key}, headers=provider.headers, timeout=provider.timeout)
    if r.status_code != 200:
        raise RuntimeError(f"[gemini] HTTP {r.status_code}: {r.text[:300]}")
    cands = r.json().get("candidates", [])
    if not cands:
        raise RuntimeError(f"[gemini] no candidates: {r.text[:300]}")
    return cands[0]["content"]["parts"][0]["text"]


def _cloudflare_chat(provider, model, messages, max_tokens, temperature):
    import requests

    url = f"{provider.base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    r = requests.post(url, json=payload, headers=provider.headers, timeout=provider.timeout)
    if r.status_code != 200:
        raise RuntimeError(f"[cloudflare] HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["result"]["response"]


# --------------------------------------------------------------------------
# Rate-limit safe round-robin fan-out
# --------------------------------------------------------------------------

@dataclass
class Rotator:
    """Round-robin across a list of (provider, model) pairs with 429 handling."""

    endpoints: list  # list of (Provider, model)
    idx: int = 0
    backoff_base: float = 3.0

    def complete(self, messages, **kw) -> str:
        attempts = len(self.endpoints) * 6
        for attempt in range(attempts):
            provider, model = self.endpoints[self.idx % len(self.endpoints)]
            self.idx += 1
            try:
                return chat(provider, model, messages, **kw)
            except Exception as e:
                if "429" in str(e):
                    wait = self.backoff_base * random.uniform(0.7, 1.3) ** (attempt + 1)
                    print(f"  429 on {provider.name}/{model}, backoff {wait:.1f}s", flush=True)
                    time.sleep(wait)
                    continue
                if attempt % len(self.endpoints) == len(self.endpoints) - 1:
                    raise
                time.sleep(1.0)
        raise RuntimeError("all endpoints exhausted")

    def model_ids(self) -> list:
        return [f"{p.name}/{m}" for p, m in self.endpoints]