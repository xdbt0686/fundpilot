"""Single-turn EventAgent supporting both blocking and streaming Q&A."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

from fundpilot.data.static_provider import get_etf_profile
from fundpilot.llm.client import ask_llm, stream_llm
from fundpilot.llm.prompts import (
    build_ask_prompt,
    build_monitor_prompt,
    get_ask_system,
    get_monitor_system,
)
from fundpilot.schemas import AgentResult

logger = logging.getLogger(__name__)
LLMCallable = Callable[[str, str], str]
StreamLLMCallable = Callable[[str, str], Iterator[str]]


def _load_profiles_for_tickers(tickers: list[str]) -> dict[str, Any]:
    profiles: dict[str, Any] = {}
    for ticker in tickers:
        profile = get_etf_profile(ticker)
        if profile:
            profiles[ticker] = profile
    return profiles


class EventAgent:
    """Stateless AI assistant that formats market context and queries the local LLM."""

    def __init__(
        self,
        llm_fn: LLMCallable | None = None,
        stream_fn: StreamLLMCallable | None = None,
    ) -> None:
        self._llm = llm_fn or ask_llm
        self._stream = stream_fn or stream_llm

    def _safe_ask(self, system_prompt: str, user_prompt: str) -> str:
        try:
            result = self._llm(system_prompt, user_prompt)
            return result.strip() if isinstance(result, str) else str(result).strip()
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            return f"LLM call failed: {type(exc).__name__}: {exc}"

    def analyze_monitor_cycle(
        self,
        current_poll: dict[str, Any],
        trigger_result: dict[str, Any],
        profiles: dict[str, Any] | None = None,
        lang: str = "zh",
    ) -> AgentResult:
        data = (current_poll or {}).get("data", {}) or {}
        if profiles is None:
            profiles = _load_profiles_for_tickers(list(data.keys()))

        answer = self._safe_ask(
            get_monitor_system(lang),
            build_monitor_prompt(current_poll, trigger_result, profiles, lang=lang),
        )
        return {
            "mode": "monitor",
            "summary": trigger_result.get("market_summary", {}),
            "events": trigger_result.get("events", []),
            "ai_text": answer,
        }

    def answer_user_question(
        self,
        user_question: str,
        current_poll: dict[str, Any],
        profiles: dict[str, Any] | None = None,
        extra_context: dict[str, Any] | None = None,
        lang: str = "zh",
    ) -> AgentResult:
        data = (current_poll or {}).get("data", {}) or {}
        if profiles is None:
            profiles = _load_profiles_for_tickers(list(data.keys()))

        answer = self._safe_ask(
            get_ask_system(lang),
            build_ask_prompt(user_question, current_poll, profiles, extra_context, lang=lang),
        )
        return {
            "mode": "ask",
            "question": user_question,
            "ai_text": answer,
        }

    def stream_user_question(
        self,
        user_question: str,
        current_poll: dict[str, Any],
        profiles: dict[str, Any] | None = None,
        extra_context: dict[str, Any] | None = None,
        lang: str = "zh",
    ) -> Iterator[str]:
        """Yield incremental answer tokens for real-time SSE delivery."""
        data = (current_poll or {}).get("data", {}) or {}
        if profiles is None:
            profiles = _load_profiles_for_tickers(list(data.keys()))

        system_prompt = get_ask_system(lang)
        user_prompt = build_ask_prompt(
            user_question, current_poll, profiles, extra_context, lang=lang
        )
        yield from self._stream(system_prompt, user_prompt)
