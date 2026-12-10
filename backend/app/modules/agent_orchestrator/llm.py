"""
Minimal JSON-mode client for a local open-source LLM (Ollama native API, e.g. Qwen2.5-3B-Instruct)
or any OpenAI-compatible endpoint. Every caller has a deterministic fallback, so an absent LLM
degrades output style, never correctness or safety.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_COOLDOWN_SECONDS = 60.0
_last_failure_at = 0.0


def llm_enabled() -> bool:
    return settings.LLM_PROVIDER.lower() not in {"", "none", "off", "disabled"}


async def chat_json(
    system: str, user: str, *, max_tokens: int = 700, schema: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Returns the parsed JSON object, or None if the LLM is disabled/unreachable/invalid.

    `schema` (JSON Schema) constrains decoding on Ollama (structured outputs); small models otherwise
    tend to echo the input JSON instead of answering.
    """
    global _last_failure_at
    if not llm_enabled() or time.monotonic() - _last_failure_at < _COOLDOWN_SECONDS:
        return None
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        async with httpx.AsyncClient(timeout=settings.LLM_TIMEOUT_SECONDS) as client:
            if settings.LLM_PROVIDER.lower() == "ollama":
                body: dict[str, Any] = {
                    "model": settings.LLM_MODEL,
                    "messages": messages,
                    "stream": False,
                    "format": schema or "json",
                    "think": False,
                    "options": {"temperature": 0.1, "num_predict": max_tokens},
                }
                resp = await client.post(f"{settings.LLM_BASE_URL.rstrip('/')}/api/chat", json=body)
                if resp.status_code == 400 and "think" in resp.text.lower():
                    body.pop("think")
                    resp = await client.post(f"{settings.LLM_BASE_URL.rstrip('/')}/api/chat", json=body)
                resp.raise_for_status()
                content = resp.json()["message"]["content"]
            else:
                headers = {"Authorization": f"Bearer {settings.LLM_API_KEY}"} if settings.LLM_API_KEY else {}
                resp = await client.post(
                    f"{settings.LLM_BASE_URL.rstrip('/')}/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": settings.LLM_MODEL,
                        "messages": messages,
                        "temperature": 0.1,
                        "max_tokens": max_tokens,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        # Transport/HTTP failure: the endpoint is down or misconfigured -> back off for a while.
        _last_failure_at = time.monotonic()
        logger.warning("LLM call failed (%s: %s); using deterministic fallback", type(exc).__name__, exc)
        return None
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError) as exc:
        # The endpoint is healthy but this answer was malformed/truncated: fall back for this call only.
        logger.warning("LLM returned invalid JSON (%s); using deterministic fallback for this step", exc)
        return None
    return parsed if isinstance(parsed, dict) else None
