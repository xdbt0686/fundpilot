"""AI Agent layers: single-turn EventAgent, Orchestrator, and typed ToolRegistry."""

from __future__ import annotations

from fundpilot.agent.critic import Critic, CriticVerdict
from fundpilot.agent.event_agent import EventAgent
from fundpilot.agent.executor import Executor, SubTaskResult, topological_layers
from fundpilot.agent.orchestrator import Orchestrator
from fundpilot.agent.planner import Planner, SubTask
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
    "Critic",
    "CriticVerdict",
    "EventAgent",
    "Executor",
    "Orchestrator",
    "Planner",
    "SubTask",
    "SubTaskResult",
    "ToolContext",
    "ToolExecutionResult",
    "ToolPermission",
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
    "get_default_registry",
    "topological_layers",
]
