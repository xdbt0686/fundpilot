"""Typed tool registry, built-in financial tools, and prompt-injection guardrails."""

from __future__ import annotations

from fundpilot.agent.tools.builtin import build_default_registry, get_default_registry
from fundpilot.agent.tools.registry import (
    ToolContext,
    ToolExecutionResult,
    ToolPermission,
    ToolRegistry,
    ToolSpec,
)
from fundpilot.agent.tools.security import sanitize_rag_output, sanitize_untrusted_text

__all__ = [
    "ToolContext",
    "ToolExecutionResult",
    "ToolPermission",
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
    "get_default_registry",
    "sanitize_rag_output",
    "sanitize_untrusted_text",
]
