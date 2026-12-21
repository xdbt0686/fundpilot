"""Unified LLM Provider abstraction supporting Ollama, OpenAI, DeepSeek, and vLLM.

Supports:
  - Native OpenAI-compatible Function/Tool Calling (`tools`, `tool_choice`)
  - Structured JSON fallback when a local model lacks native tool-calling support
  - Accurate token usage accounting (`prompt_tokens`, `completion_tokens`, `total_tokens`)
  - Streaming chat completions over SSE
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import requests

from fundpilot.config import (
    get_llm_api_key,
    get_llm_base_url,
    get_llm_model,
    get_llm_provider_name,
    get_ollama_timeout,
)
from fundpilot.llm.client import strip_meta_commentary
from fundpilot.utils.json_extract import extract_json_object

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Token accounting returned by an LLM call (or estimated if server omits usage)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated=self.estimated or other.estimated,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


@dataclass
class ToolCallRequest:
    """Normalized tool invocation emitted by an LLM reasoning step."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments or json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class LLMResponse:
    """Structured response from a single LLM chat completion turn."""

    content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    provider: str = ""
    finish_reason: str = "stop"
    latency_ms: int = 0

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def to_assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        return msg


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Conservative bilingual estimator (~2.5 chars/token for mixed Chinese + English JSON)
    return max(1, int(len(text) / 2.8))


def _parse_tool_arguments(raw: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    raw_str = str(raw or "").strip()
    if not raw_str:
        return {}, "{}"
    try:
        parsed = json.loads(raw_str)
        if isinstance(parsed, dict):
            return parsed, raw_str
    except json.JSONDecodeError:
        pass
    extracted = extract_json_object(raw_str)
    if isinstance(extracted, dict):
        return extracted, raw_str
    return {}, raw_str


def _parse_native_tool_calls(raw_calls: Any) -> list[ToolCallRequest]:
    if not isinstance(raw_calls, list):
        return []
    parsed: list[ToolCallRequest] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args, raw_args = _parse_tool_arguments(fn.get("arguments"))
        call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        parsed.append(ToolCallRequest(id=call_id, name=name, arguments=args, raw_arguments=raw_args))
    return parsed


def _parse_fallback_json_tool_calls(content: str, allowed_tools: set[str]) -> list[ToolCallRequest]:
    """Fallback parser when a local model emits JSON tool calls inside plain text content."""
    obj = extract_json_object(content)
    if not isinstance(obj, dict):
        return []

    raw_list = obj.get("tool_calls")
    if isinstance(raw_list, list):
        results: list[ToolCallRequest] = []
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("tool") or "").strip()
            if name and (not allowed_tools or name in allowed_tools):
                args, raw_args = _parse_tool_arguments(entry.get("arguments") or entry.get("args"))
                results.append(
                    ToolCallRequest(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                    )
                )
        return results

    single_name = str(obj.get("tool") or obj.get("name") or "").strip()
    if single_name and (not allowed_tools or single_name in allowed_tools):
        args, raw_args = _parse_tool_arguments(obj.get("arguments") or obj.get("args"))
        return [
            ToolCallRequest(
                id=f"call_{uuid.uuid4().hex[:10]}",
                name=single_name,
                arguments=args,
                raw_arguments=raw_args,
            )
        ]
    return []


def _extract_usage(data: dict[str, Any], messages: list[dict[str, Any]], content: str) -> TokenUsage:
    raw_usage = data.get("usage")
    if isinstance(raw_usage, dict) and (
        raw_usage.get("prompt_tokens") or raw_usage.get("completion_tokens")
    ):
        pt = int(raw_usage.get("prompt_tokens") or 0)
        ct = int(raw_usage.get("completion_tokens") or 0)
        tt = int(raw_usage.get("total_tokens") or (pt + ct))
        return TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt, estimated=False)

    prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
    pt = _estimate_tokens(prompt_text)
    ct = _estimate_tokens(content)
    return TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct, estimated=True)


class BaseLLMProvider(ABC):
    """Protocol implemented by all FundPilot LLM backends."""

    provider_name: str = "base"
    model: str = ""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Execute a chat completion turn with optional native tool calling."""

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield incremental text deltas for SSE streaming."""

    def ask(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2) -> str:
        """Convenience wrapper compatible with legacy `LLMCallable(system, user) -> str`."""
        resp = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        return strip_meta_commentary(resp.content)


class OpenAICompatibleProvider(BaseLLMProvider):
    """Unified client for Ollama (/v1), OpenAI, DeepSeek, and vLLM endpoints."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        provider_name: str | None = None,
        timeout: float | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.provider_name = (provider_name or get_llm_provider_name()).lower()
        self.base_url = (base_url or get_llm_base_url(self.provider_name)).rstrip("/")
        self.model = model or get_llm_model()
        self.api_key = api_key if api_key is not None else get_llm_api_key(self.provider_name)
        self.timeout = timeout if timeout is not None else get_ollama_timeout()
        self._session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _build_json_tool_fallback_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        tool_catalog = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"].get("parameters", {}),
            }
            for t in tools
            if isinstance(t.get("function"), dict)
        ]
        instruction = (
            "You have access to the following tools. To invoke one or more tools, respond ONLY "
            'with a JSON object: {"tool_calls": [{"name": "<tool_name>", "arguments": {...}}]}. '
            "If you have enough information, respond directly in natural language without JSON.\n"
            f"Tools:\n{json.dumps(tool_catalog, ensure_ascii=False)}"
        )
        patched = list(messages)
        if patched and patched[0].get("role") == "system":
            patched[0] = {
                "role": "system",
                "content": f"{patched[0].get('content', '')}\n\n{instruction}",
            }
        else:
            patched.insert(0, {"role": "system", "content": instruction})
        return patched

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        allowed_tool_names = {
            str(t.get("function", {}).get("name", ""))
            for t in (tools or [])
            if isinstance(t, dict)
        }

        resp = self._session.post(
            self._endpoint(),
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )

        # Graceful fallback when a local model rejects native `tools` parameter (HTTP 400)
        used_fallback = False
        if resp.status_code == 400 and tools:
            body_preview = resp.text[:300].lower()
            if "tool" in body_preview or "function" in body_preview or "unsupported" in body_preview:
                logger.info(
                    "Model %s rejected native tools parameter; retrying with JSON schema fallback.",
                    self.model,
                )
                used_fallback = True
                fallback_payload = {
                    "model": self.model,
                    "messages": self._build_json_tool_fallback_messages(messages, tools),
                    "temperature": temperature,
                    "stream": False,
                }
                if max_tokens is not None:
                    fallback_payload["max_tokens"] = max_tokens
                resp = self._session.post(
                    self._endpoint(),
                    headers=self._headers(),
                    json=fallback_payload,
                    timeout=self.timeout,
                )

        resp.raise_for_status()
        data = resp.json()
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        raw_content = str(message.get("content") or "").strip()
        finish_reason = str(choice.get("finish_reason") or "stop")

        tool_calls = _parse_native_tool_calls(message.get("tool_calls"))
        if not tool_calls and tools and (used_fallback or '"tool_calls"' in raw_content):
            tool_calls = _parse_fallback_json_tool_calls(raw_content, allowed_tool_names)
            if tool_calls:
                finish_reason = "tool_calls"

        usage = _extract_usage(data, messages, raw_content)
        return LLMResponse(
            content="" if tool_calls and used_fallback else raw_content,
            tool_calls=tool_calls,
            usage=usage,
            model=str(data.get("model") or self.model),
            provider=self.provider_name,
            finish_reason=finish_reason,
            latency_ms=elapsed_ms,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        with self._session.post(
            self._endpoint(),
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as resp:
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


def get_llm_provider(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
) -> OpenAICompatibleProvider:
    """Instantiate the configured LLM provider (Ollama / OpenAI / DeepSeek / vLLM)."""
    return OpenAICompatibleProvider(
        provider_name=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
    )
