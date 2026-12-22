"""Serializable state models for the v3.0 autonomous StateGraph Agent Runtime."""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from fundpilot.config import utc_now_iso


class AgentStatus(str, Enum):
    """Lifecycle status of an autonomous agent execution thread."""

    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentSpan(BaseModel):
    """Single observable telemetry span inside an agent run (Thought / Tool / Critic / HITL)."""

    span_id: str = Field(default_factory=lambda: f"sp_{uuid.uuid4().hex[:10]}")
    step: int = 0
    kind: Literal["reasoning", "tool_call", "critic", "approval_gate", "final"]
    name: str
    status: Literal["ok", "error", "blocked", "needs_revision"] = "ok"
    input_data: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)


class PendingApproval(BaseModel):
    """Paused state-mutating tool invocation awaiting explicit human approval (HITL)."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    batch_index: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


class AgentState(BaseModel):
    """Complete JSON-serializable state snapshot for checkpointing, resuming, and tracing."""

    thread_id: str = Field(default_factory=lambda: f"thr_{uuid.uuid4().hex[:12]}")
    question: str
    lang: str = "zh"
    watchlist: list[str] = Field(default_factory=list)
    status: AgentStatus = AgentStatus.RUNNING

    step: int = 0
    max_steps: int = 8
    max_tokens_budget: int = 24_000
    critic_revisions: int = 0
    max_critic_revisions: int = 2

    messages: list[dict[str, Any]] = Field(default_factory=list)
    raw_tool_outputs: dict[str, Any] = Field(default_factory=dict)
    seen_call_signatures: dict[str, int] = Field(default_factory=dict)
    spans: list[AgentSpan] = Field(default_factory=list)
    pending_approval: PendingApproval | None = None
    pending_approval_queue: list[PendingApproval] = Field(default_factory=list)

    draft_answer: str = ""
    final_answer: str = ""
    critic_passed: bool = False
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    self_corrections: int = 0
    rag_hits: list[dict[str, Any]] = Field(default_factory=list)

    started_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    def touch(self) -> None:
        self.updated_at = utc_now_iso()

    def record_span(self, span: AgentSpan) -> None:
        self.spans.append(span)
        self.total_prompt_tokens += span.prompt_tokens
        self.total_completion_tokens += span.completion_tokens
        self.touch()

    def to_checkpoint_dict(self) -> dict[str, Any]:
        """Serialize full state into a JSON-safe dict for persistent Checkpointer storage."""
        return self.model_dump(mode="json")

    @classmethod
    def from_checkpoint_dict(cls, payload: dict[str, Any]) -> AgentState:
        """Rehydrate an AgentState from a persisted checkpoint dictionary."""
        return cls.model_validate(payload)

    def to_run_summary(self, latency_ms: int) -> dict[str, Any]:
        """Produce a clean API/SSE summary compatible with observability & eval consumers."""
        tool_spans = [s for s in self.spans if s.kind == "tool_call"]
        return {
            "thread_id": self.thread_id,
            "question": self.question,
            "status": self.status.value,
            "final_answer": self.final_answer,
            "steps": self.step,
            "critic_passed": self.critic_passed,
            "critic_revisions": self.critic_revisions,
            "self_corrections": self.self_corrections,
            "tools_used": [s.name for s in tool_spans],
            "pending_approval": (
                self.pending_approval.model_dump(mode="json") if self.pending_approval else None
            ),
            "pending_approval_queue_size": len(self.pending_approval_queue),
            "rag_hits": self.rag_hits,
            "usage": {
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "spans": [s.model_dump(mode="json") for s in self.spans],
            "latency_ms": latency_ms,
            "timestamp": self.updated_at,
        }
