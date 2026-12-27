from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class BrainError(RuntimeError):
    """Raised when an optional LLM backend cannot answer."""


def generate_reply(
    prompt: str,
    backend: str = "none",
    model: str | None = None,
    context: list[dict[str, str]] | None = None,
    preferences: dict[str, Any] | None = None,
) -> str | None:
    """Return a conversational reply from an optional local/free-tier backend."""
    backend = (backend or "none").strip().lower()
    if backend == "none":
        return None
    if backend == "ollama":
        return _ollama_reply(
            prompt,
            model or os.getenv("BEN_OLLAMA_MODEL", "llama3.2"),
            context=context,
            preferences=preferences,
        )
    raise BrainError(f"Unsupported brain backend: {backend}")


def _ollama_reply(
    prompt: str,
    model: str,
    context: list[dict[str, str]] | None = None,
    preferences: dict[str, Any] | None = None,
) -> str:
    payload = {
        "model": model,
        "prompt": _system_prompt(prompt, context=context, preferences=preferences),
        "stream": False,
    }
    request = urllib.request.Request(
        os.getenv("BEN_OLLAMA_URL", "http://localhost:11434/api/generate"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(os.getenv("BEN_OLLAMA_TIMEOUT", "60"))) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise BrainError(f"Ollama did not answer: {exc}") from exc
    return str(data.get("response") or "").strip()


def _system_prompt(
    prompt: str,
    context: list[dict[str, str]] | None = None,
    preferences: dict[str, Any] | None = None,
) -> str:
    context_lines = []
    for item in context or []:
        role = str(item.get("role") or "user")
        content = str(item.get("content") or "")
        if content:
            context_lines.append(f"{role}: {content}")
    pref_text = json.dumps(preferences or {}, ensure_ascii=True)
    return (
        "You are Ben, a concise local Windows desktop voice assistant. "
        "Everything is running locally. Answer in 1-3 sentences unless the user asks for detail. "
        "Sound calm, mature, and useful. "
        "If the user seems to be asking for Spotify or Chrome control, suggest the exact command they can say. "
        f"Known user preferences: {pref_text}\n"
        f"Recent conversation:\n{chr(10).join(context_lines[-8:])}\n"
        f"User: {prompt}"
    )

