from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from claims_rag.config import Settings

logger = logging.getLogger(__name__)


async def generate_answer(
    settings: Settings,
    client: httpx.AsyncClient,
    *,
    system_prompt: str,
    user_prompt: str,
) -> str:
    if settings.openai_api_key and settings.openai_base_url:
        return await _openai_compatible(settings, client, system_prompt, user_prompt)
    return await _ollama(settings, client, system_prompt, user_prompt)


async def _ollama(
    settings: Settings,
    client: httpx.AsyncClient,
    system_prompt: str,
    user_prompt: str,
) -> str:
    url = settings.ollama_base_url.rstrip("/") + "/api/chat"
    payload: dict[str, Any] = {
        "model": settings.ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    r = await client.post(url, json=payload, timeout=120.0)
    r.raise_for_status()
    data = r.json()
    return (data.get("message") or {}).get("content") or ""


async def _openai_compatible(
    settings: Settings,
    client: httpx.AsyncClient,
    system_prompt: str,
    user_prompt: str,
) -> str:
    base = (settings.openai_base_url or "").rstrip("/")
    url = f"{base}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    payload = {
        "model": settings.openai_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    r = await client.post(url, headers=headers, json=payload, timeout=120.0)
    r.raise_for_status()
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        logger.error("Unexpected LLM payload: %s", json.dumps(data)[:500])
        raise RuntimeError("Malformed chat completion response") from e
