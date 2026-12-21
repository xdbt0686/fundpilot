"""Ollama LLM client and bilingual prompt builders."""

from __future__ import annotations

from fundpilot.llm.client import ask_llm, stream_llm, strip_meta_commentary
from fundpilot.llm.prompts import (
    COMPARE_SYSTEM,
    OVERLAP_SYSTEM,
    PORTFOLIO_SYSTEM,
    build_ask_prompt,
    build_compare_prompt,
    build_critic_prompt,
    build_executor_prompt,
    build_monitor_prompt,
    build_overlap_prompt,
    build_planner_prompt,
    build_portfolio_prompt,
    build_recommend_prompt,
    build_synthesizer_prompt,
    get_ask_system,
    get_critic_system,
    get_executor_system,
    get_monitor_system,
    get_planner_system,
    get_recommend_system,
    get_synthesizer_system,
)

__all__ = [
    "COMPARE_SYSTEM",
    "OVERLAP_SYSTEM",
    "PORTFOLIO_SYSTEM",
    "ask_llm",
    "build_ask_prompt",
    "build_compare_prompt",
    "build_critic_prompt",
    "build_executor_prompt",
    "build_monitor_prompt",
    "build_overlap_prompt",
    "build_planner_prompt",
    "build_portfolio_prompt",
    "build_recommend_prompt",
    "build_synthesizer_prompt",
    "get_ask_system",
    "get_critic_system",
    "get_executor_system",
    "get_monitor_system",
    "get_planner_system",
    "get_recommend_system",
    "get_synthesizer_system",
    "stream_llm",
    "strip_meta_commentary",
]
