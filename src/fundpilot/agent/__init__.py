"""AI Agent layers: EventAgent, v2 Orchestrator, v3 StateGraph AgentRuntime, and typed ToolRegistry."""

from __future__ import annotations

from fundpilot.agent.critic import Critic, CriticVerdict
from fundpilot.agent.event_agent import EventAgent
from fundpilot.agent.executor import Executor, SubTaskResult, topological_layers
from fundpilot.agent.memory import (
    ExtractedMemory,
    compress_thread_messages,
    extract_user_memories,
    format_memory_context,
    rank_relevant_memories,
)
from fundpilot.agent.orchestrator import Orchestrator
from fundpilot.agent.planner import Planner, SubTask
from fundpilot.agent.runtime import AgentRuntime, build_agent_system_prompt
from fundpilot.agent.state import AgentSpan, AgentState, AgentStatus, PendingApproval
from fundpilot.agent.tools import (
    ToolContext,
    ToolExecutionResult,
    ToolPermission,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
    get_default_registry,
)

__all__ = [
    "AgentRuntime",
    "AgentSpan",
    "AgentState",
    "AgentStatus",
    "Critic",
    "CriticVerdict",
    "EventAgent",
    "Executor",
    "ExtractedMemory",
    "Orchestrator",
    "PendingApproval",
    "Planner",
    "SubTask",
    "SubTaskResult",
    "ToolContext",
    "ToolExecutionResult",
    "ToolPermission",
    "ToolRegistry",
    "ToolSpec",
    "build_agent_system_prompt",
    "build_default_registry",
    "compress_thread_messages",
    "extract_user_memories",
    "format_memory_context",
    "get_default_registry",
    "rank_relevant_memories",
    "topological_layers",
]
