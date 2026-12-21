"""Ollama OpenAI-compatible HTTP client with pooling, streaming SSE, and cleanup."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Any

import requests

from fundpilot.config import get_ollama_base_url, get_ollama_model, get_ollama_timeout

logger = logging.getLogger(__name__)

_SESSION = requests.Session()

_GUARD_PREFIX = (
    "STOP. Do NOT describe, explain, or comment on the structure of any data. "
    "Do NOT say things like 'Let me break down', 'Here is a breakdown', "
    "'The JSON contains', 'The structure is', or similar meta-commentary. "
    "Answer the question directly and only.\n\n"
)

_META_PATTERNS = re.compile(
    r"^.*("
    r"the data (provided|contains|shows|includes)|"
    r"let('s| me) (break|analyze|look|examine)|"
    r"here('s| is) (a |the )?(breakdown|analysis|summary|overview)|"
    r"the (json|structure|input|provided) (is|contains|shows|has)|"
    r"based on (the |this )?(data|input|json|information) provided|"
    r"for (a |the )?(focused |detailed |more )?analysis|"
    r"if you need (more|further|additional)|"
    r"please (specify|let me know|feel free)"
    r").*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_meta_commentary(text: str) -> str:
    """Strip paragraphs that are pure LLM meta-commentary about input JSON structure."""
    lines = text.splitlines()
    cleaned = []
    skip_block = False

    for line in lines:
        stripped = line.strip()
        if _META_PATTERNS.match(stripped):
            skip_block = True
            continue
        if not stripped:
            skip_block = False
        if not skip_block:
            cleaned.append(line)

    result = "\n".join(cleaned).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result if result else text


def _build_payload(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    apply_guard: bool = True,
    stream: bool = False,
) -> dict[str, Any]:
    content = (_GUARD_PREFIX + user_prompt) if apply_guard else user_prompt
    return {
        "model": model or get_ollama_model(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "stream": stream,
    }


def ask_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    apply_guard: bool = True,
) -> str:
    """Send a non-streaming chat completion request to Ollama and return cleaned text."""
    resolved_url = (base_url or get_ollama_base_url()).rstrip("/")
    resolved_timeout = timeout if timeout is not None else get_ollama_timeout()
    url = f"{resolved_url}/v1/chat/completions"
    payload = _build_payload(
        system_prompt, user_prompt, model=model, apply_guard=apply_guard, stream=False
    )

    logger.debug("Calling Ollama model=%s url=%s", payload["model"], url)
    resp = _SESSION.post(url, json=payload, timeout=resolved_timeout)
    resp.raise_for_status()
    data = resp.json()

    try:
        text = str(data["choices"][0]["message"]["content"]).strip()
        return strip_meta_commentary(text)
    except (KeyError, IndexError, TypeError):
        return str(data)


def stream_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    apply_guard: bool = True,
) -> Iterator[str]:
    """Stream token deltas from Ollama's OpenAI-compatible chat completions endpoint."""
    resolved_url = (base_url or get_ollama_base_url()).rstrip("/")
    resolved_timeout = timeout if timeout is not None else get_ollama_timeout()
    url = f"{resolved_url}/v1/chat/completions"
    payload = _build_payload(
        system_prompt, user_prompt, model=model, apply_guard=apply_guard, stream=True
    )

    logger.debug("Streaming Ollama model=%s url=%s", payload["model"], url)
    with _SESSION.post(url, json=payload, timeout=resolved_timeout, stream=True) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield str(delta)
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                continue
