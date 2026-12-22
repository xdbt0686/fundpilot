"""Comprehensive tests for M5.2: autonomous StateGraph AgentRuntime, self-correction, and HITL."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, Field

from fundpilot.agent.runtime import AgentRuntime
from fundpilot.agent.state import AgentState, AgentStatus
from fundpilot.agent.tools import (
    ToolContext,
    ToolPermission,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
)
from fundpilot.llm.provider import BaseLLMProvider, LLMResponse, TokenUsage, ToolCallRequest


class _ScriptedProvider(BaseLLMProvider):
    """Deterministic LLM mock that replays scripted tool calls / answers and records inputs."""

    provider_name = "mock"
    model = "mock-agent-v3"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self._responses:
            return LLMResponse(content="Fallback grounded answer.", usage=TokenUsage(20, 10, 30))
        return self._responses.pop(0)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        yield "ok"


def _sample_poll() -> dict[str, Any]:
    return {
        "polled_at": "2026-12-21T16:00:00+00:00",
        "data": {
            "VUAG": {"price": 102.5, "daily_change_pct": 1.85, "currency": "GBP"},
            "XNAQ": {"price": 45.2, "daily_change_pct": -0.90, "currency": "GBP"},
        },
    }


def test_agent_runtime_parallel_tools_and_span_accounting():
    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(id="c1", name="poll", arguments={}),
                    ToolCallRequest(id="c2", name="profile", arguments={"ticker": "XNAQ"}),
                ],
                usage=TokenUsage(100, 25, 125),
            ),
            LLMResponse(
                content="VUAG 今日上涨 +1.85%，XNAQ（ISIN IE00BMFKG444，费率 0.20%）小幅下跌 -0.90%。",
                usage=TokenUsage(180, 45, 225),
            ),
        ]
    )

    events: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    runtime = AgentRuntime(provider=provider, registry=build_default_registry())

    result = runtime.run(
        "帮我查下 VUAG 今天表现和 XNAQ 档案",
        current_poll=_sample_poll(),
        watchlist=["VUAG", "XNAQ"],
        on_event=events.append,
        on_checkpoint=lambda st: checkpoints.append(st.to_checkpoint_dict()),
    )

    assert result["status"] == "completed"
    assert result["critic_passed"] is True
    assert result["steps"] == 2
    assert set(result["tools_used"]) == {"poll", "profile"}
    assert result["usage"]["total_tokens"] == 350
    assert len(checkpoints) >= 2
    assert any(ev["type"] == "tool_done" and ev["tool"] == "profile" for ev in events)
    assert any(ev["type"] == "final" for ev in events)


def test_agent_runtime_self_corrects_validation_error():
    class _StrictArgs(BaseModel):
        n_paths: int = Field(..., ge=1_000, le=100_000)

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="fast_mc",
            description="Run Monte Carlo simulation",
            args_schema=_StrictArgs,
            handler=lambda args, _ctx: {"cvar_95_pct": 24.5, "n_paths": args.n_paths},
        )
    )

    provider = _ScriptedProvider(
        [
            # Step 1: LLM passes invalid n_paths=50 (< 1000)
            LLMResponse(
                tool_calls=[ToolCallRequest(id="c1", name="fast_mc", arguments={"n_paths": 50})],
                usage=TokenUsage(60, 15, 75),
            ),
            # Step 2: Agent reads validation_error + retry_hint and fixes n_paths=10000
            LLMResponse(
                tool_calls=[ToolCallRequest(id="c2", name="fast_mc", arguments={"n_paths": 10_000})],
                usage=TokenUsage(110, 15, 125),
            ),
            LLMResponse(
                content="已完成 10,000 路径蒙特卡洛模拟，95% CVaR 为 24.5%。",
                usage=TokenUsage(150, 25, 175),
            ),
        ]
    )

    runtime = AgentRuntime(provider=provider, registry=reg)
    result = runtime.run("帮我跑风险模拟", current_poll=_sample_poll(), watchlist=["VUAG"])

    assert result["status"] == "completed"
    assert result["self_corrections"] == 1
    assert result["steps"] == 3
    # Verify structured validation error was fed into step 2 messages
    step2_tool_msgs = [m for m in provider.calls[1] if m["role"] == "tool"]
    assert "validation_error" in step2_tool_msgs[0]["content"]
    assert "24.5%" in result["final_answer"]


def test_agent_runtime_low_confidence_rag_triggers_query_rewrite():
    class _RagArgs(BaseModel):
        query: str

    def _mock_rag(args: _RagArgs, _ctx: ToolContext) -> dict[str, Any]:
        if "obscure" in args.query:
            return {"query": args.query, "low_confidence": True, "hits": []}
        return {
            "query": args.query,
            "low_confidence": False,
            "hits": [
                {
                    "citation": 1,
                    "ticker": "VUAG",
                    "title": "Vanguard VUAG Factsheet",
                    "source": "factsheet",
                    "score": 0.91,
                    "text": "VUAG TER is 0.07%.",
                }
            ],
        }

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="news_rag",
            description="Hybrid RAG",
            args_schema=_RagArgs,
            handler=_mock_rag,
            sanitize_external_text=True,
        )
    )

    provider = _ScriptedProvider(
        [
            LLMResponse(tool_calls=[ToolCallRequest(id="r1", name="news_rag", arguments={"query": "obscure term"})]),
            LLMResponse(tool_calls=[ToolCallRequest(id="r2", name="news_rag", arguments={"query": "VUAG TER fee"})]),
            LLMResponse(content="根据检索证据 [1]，VUAG 的年化费率 TER 为 0.07%。"),
        ]
    )

    runtime = AgentRuntime(provider=provider, registry=reg)
    result = runtime.run("VUAG 费率是多少？", current_poll=_sample_poll(), watchlist=["VUAG"])

    assert result["status"] == "completed"
    assert result["critic_passed"] is True
    assert len(result["rag_hits"]) == 1
    # Verify low_confidence guidance was injected after step 1
    obs1 = json.loads(next(m for m in provider.calls[1] if m["role"] == "tool")["content"])
    assert "guidance" in obs1
    assert "low_confidence" in obs1["guidance"]


def test_critic_defect_routes_back_to_reasoning_for_extra_tool_call():
    """Verify v3 Critic feeds defects into State so the Agent can call an extra tool (not just rewrite)."""
    provider = _ScriptedProvider(
        [
            # Step 1: Agent fetches poll (VUAG +1.85%)
            LLMResponse(tool_calls=[ToolCallRequest(id="p1", name="poll", arguments={})]),
            # Step 2: Agent hallucinates direction ("VUAG 今日下跌") -> Critic MUST reject!
            LLMResponse(content="VUAG 今日下跌严重，建议观望。"),
            # Step 3: After receiving Critic defect, Agent calls profile tool to double-check & enrich
            LLMResponse(tool_calls=[ToolCallRequest(id="p2", name="profile", arguments={"ticker": "VUAG"})]),
            # Step 4: Agent writes grounded answer matching real poll (+1.85%)
            LLMResponse(content="更正：VUAG 今日实际上涨 +1.85%（价格 102.5 GBP），其费率为 0.07%。"),
        ]
    )

    runtime = AgentRuntime(provider=provider, registry=build_default_registry())
    result = runtime.run("VUAG 今天表现如何？", current_poll=_sample_poll(), watchlist=["VUAG"])

    assert result["status"] == "completed"
    assert result["critic_passed"] is True
    assert result["critic_revisions"] == 1
    assert result["self_corrections"] == 1
    assert result["tools_used"] == ["poll", "profile"]
    assert "+1.85%" in result["final_answer"]


def test_loop_breaker_and_max_steps_guardrail():
    provider = _ScriptedProvider(
        [
            LLMResponse(tool_calls=[ToolCallRequest(id="c1", name="poll", arguments={})]),
            LLMResponse(tool_calls=[ToolCallRequest(id="c2", name="poll", arguments={})]),
            # 3rd identical poll call must trigger loop_detected instead of executing again
            LLMResponse(tool_calls=[ToolCallRequest(id="c3", name="poll", arguments={})]),
            # Forced finalization at max_steps=4
            LLMResponse(content="已基于最新行情汇总：VUAG 今日上涨 +1.85%。"),
        ]
    )

    runtime = AgentRuntime(provider=provider, registry=build_default_registry(), max_steps=4)
    result = runtime.run("查行情", current_poll=_sample_poll(), watchlist=["VUAG"])

    assert result["status"] == "completed"
    assert result["steps"] == 4
    assert result["self_corrections"] >= 1
    tool_msgs_before_final = [m for m in provider.calls[3] if m["role"] == "tool"]
    assert any("loop_detected" in m["content"] for m in tool_msgs_before_final)


def test_hitl_approval_interrupt_checkpoint_and_resume():
    executed_payloads: list[dict[str, Any]] = []

    class _FocusArgs(BaseModel):
        tickers: list[str] = Field(..., min_length=1)

    def _update_focus(args: _FocusArgs, _ctx: ToolContext) -> dict[str, Any]:
        executed_payloads.append({"tickers": args.tickers})
        return {"focus_tickers": args.tickers, "updated": True}

    reg = build_default_registry()
    reg.register(
        ToolSpec(
            name="update_focus_tickers",
            description="Update pinned focus tickers (requires user approval)",
            args_schema=_FocusArgs,
            handler=_update_focus,
            permission=ToolPermission.REQUIRES_APPROVAL,
        )
    )

    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="hitl_1",
                        name="update_focus_tickers",
                        arguments={"tickers": ["VUAG", "XNAQ"]},
                    )
                ]
            ),
            LLMResponse(content="已按你的批准将重点关注列表更新为 VUAG 和 XNAQ。"),
        ]
    )

    saved_checkpoints: list[dict[str, Any]] = []
    runtime = AgentRuntime(provider=provider, registry=reg)

    # 1. Run pauses at HITL gate without executing side effect
    paused = runtime.run(
        "把 VUAG 和 XNAQ 设为重点关注",
        current_poll=_sample_poll(),
        watchlist=["VUAG", "XNAQ"],
        on_checkpoint=lambda st: saved_checkpoints.append(st.to_checkpoint_dict()),
    )
    assert paused["status"] == "waiting_approval"
    assert paused["pending_approval"]["tool_name"] == "update_focus_tickers"
    assert executed_payloads == []

    # 2. Rehydrate from serialized JSON checkpoint (simulating process restart / HTTP resume)
    rehydrated = AgentState.from_checkpoint_dict(saved_checkpoints[-1])
    assert rehydrated.status == AgentStatus.WAITING_APPROVAL

    # 3. Resume with approval + edited arguments
    resumed = runtime.resume(
        rehydrated,
        decision="approve",
        edited_args={"tickers": ["VUAG", "XNAQ", "VWRP"]},
        current_poll=_sample_poll(),
    )
    assert resumed["status"] == "completed"
    assert executed_payloads == [{"tickers": ["VUAG", "XNAQ", "VWRP"]}]
    assert resumed["pending_approval"] is None


def test_hitl_mixed_batch_preserves_sibling_readonly_tools_and_message_contract():
    """Regression test: [poll, update_focus_tickers, profile] must NOT drop poll or profile."""
    poll_runs = 0
    profile_runs = 0
    focus_runs: list[list[str]] = []

    class _EmptyArgs(BaseModel):
        pass

    class _TickerArgs(BaseModel):
        ticker: str

    class _FocusArgs(BaseModel):
        tickers: list[str] = Field(..., min_length=1)

    def _run_poll(_args: _EmptyArgs, _ctx: ToolContext) -> dict[str, Any]:
        nonlocal poll_runs
        poll_runs += 1
        return {"VUAG": {"price": 102.5, "daily_change_pct": 1.85}}

    def _run_profile(args: _TickerArgs, _ctx: ToolContext) -> dict[str, Any]:
        nonlocal profile_runs
        profile_runs += 1
        return {"ticker": args.ticker, "ter": "0.20%"}

    def _run_focus(args: _FocusArgs, _ctx: ToolContext) -> dict[str, Any]:
        focus_runs.append(list(args.tickers))
        return {"focus_tickers": args.tickers, "updated": True}

    reg = ToolRegistry()
    reg.register(ToolSpec(name="poll", description="Poll prices", args_schema=_EmptyArgs, handler=_run_poll))
    reg.register(ToolSpec(name="profile", description="ETF profile", args_schema=_TickerArgs, handler=_run_profile))
    reg.register(
        ToolSpec(
            name="update_focus_tickers",
            description="Update focus tickers",
            args_schema=_FocusArgs,
            handler=_run_focus,
            permission=ToolPermission.REQUIRES_APPROVAL,
        )
    )

    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(id="c1", name="poll", arguments={}),
                    ToolCallRequest(
                        id="c2",
                        name="update_focus_tickers",
                        arguments={"tickers": ["VUAG", "XNAQ"]},
                    ),
                    ToolCallRequest(id="c3", name="profile", arguments={"ticker": "XNAQ"}),
                ]
            ),
            LLMResponse(content="VUAG 今日上涨 +1.85%，XNAQ 费率 0.20%，并已更新重点关注列表。"),
        ]
    )

    checkpoints: list[dict[str, Any]] = []
    runtime = AgentRuntime(provider=provider, registry=reg)

    paused = runtime.run(
        "查行情和 XNAQ 费率，并更新重点关注",
        current_poll=_sample_poll(),
        watchlist=["VUAG", "XNAQ"],
        on_checkpoint=lambda st: checkpoints.append(st.to_checkpoint_dict()),
    )

    # Both sibling read-only tools MUST have executed BEFORE pausing at HITL
    assert paused["status"] == "waiting_approval"
    assert paused["pending_approval"]["call_id"] == "c2"
    assert paused["pending_approval_queue_size"] == 0
    assert poll_runs == 1
    assert profile_runs == 1
    assert focus_runs == []

    # Rehydrate from JSON checkpoint and approve
    rehydrated = AgentState.from_checkpoint_dict(checkpoints[-1])
    pre_resume_tool_ids = {m["tool_call_id"] for m in rehydrated.messages if m.get("role") == "tool"}
    assert pre_resume_tool_ids == {"c1", "c3"}

    resumed = runtime.resume(rehydrated, decision="approve", current_poll=_sample_poll())
    assert resumed["status"] == "completed"
    # Sibling read-only tools ran exactly once (neither lost nor duplicated)
    assert poll_runs == 1
    assert profile_runs == 1
    assert focus_runs == [["VUAG", "XNAQ"]]
    assert set(resumed["tools_used"]) == {"poll", "profile", "update_focus_tickers"}

    # Strict OpenAI/DeepSeek Chat Completions invariant: every tool_call_id has a tool message
    second_llm_messages = provider.calls[1]
    assistant_msg = next(m for m in second_llm_messages if m.get("role") == "assistant")
    expected_ids = {tc["id"] for tc in assistant_msg["tool_calls"]}
    observed_ids = {m["tool_call_id"] for m in second_llm_messages if m.get("role") == "tool"}
    assert expected_ids == {"c1", "c2", "c3"}
    assert observed_ids == expected_ids


def test_hitl_multiple_approval_tools_in_same_turn_queue_sequentially():
    """Regression test: [poll, update_focus_tickers, save_rebalance_plan] pauses sequentially."""
    focus_calls: list[list[str]] = []
    plan_calls: list[str] = []

    class _FocusArgs(BaseModel):
        tickers: list[str] = Field(..., min_length=1)

    class _PlanArgs(BaseModel):
        title: str

    reg = build_default_registry()
    reg.register(
        ToolSpec(
            name="update_focus_tickers",
            description="Update focus tickers",
            args_schema=_FocusArgs,
            handler=lambda args, _ctx: (focus_calls.append(args.tickers) or {"updated": True}),
            permission=ToolPermission.REQUIRES_APPROVAL,
        )
    )
    reg.register(
        ToolSpec(
            name="save_rebalance_plan",
            description="Save rebalance plan",
            args_schema=_PlanArgs,
            handler=lambda args, _ctx: (plan_calls.append(args.title) or {"saved": True}),
            permission=ToolPermission.REQUIRES_APPROVAL,
        )
    )

    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(id="c1", name="poll", arguments={}),
                    ToolCallRequest(id="c2", name="update_focus_tickers", arguments={"tickers": ["VUAG"]}),
                    ToolCallRequest(id="c3", name="save_rebalance_plan", arguments={"title": "Q4 Plan"}),
                ]
            ),
            LLMResponse(content="已更新关注列表并取消保存再平衡计划，VUAG 今日上涨 +1.85%。"),
        ]
    )

    checkpoints: list[dict[str, Any]] = []
    runtime = AgentRuntime(provider=provider, registry=reg)

    # Turn 1: poll executes, pauses on c2 with c3 queued
    paused_1 = runtime.run(
        "查行情、更新关注列表并保存再平衡计划",
        current_poll=_sample_poll(),
        watchlist=["VUAG"],
        on_checkpoint=lambda st: checkpoints.append(st.to_checkpoint_dict()),
    )
    assert paused_1["status"] == "waiting_approval"
    assert paused_1["pending_approval"]["call_id"] == "c2"
    assert paused_1["pending_approval_queue_size"] == 1
    assert len(provider.calls) == 1

    # First resume: approve c2 -> executes c2, MUST pause on c3 WITHOUT calling LLM prematurely!
    st_1 = AgentState.from_checkpoint_dict(checkpoints[-1])
    paused_2 = runtime.resume(
        st_1,
        decision="approve",
        current_poll=_sample_poll(),
        on_checkpoint=lambda st: checkpoints.append(st.to_checkpoint_dict()),
    )
    assert paused_2["status"] == "waiting_approval"
    assert paused_2["pending_approval"]["call_id"] == "c3"
    assert paused_2["pending_approval_queue_size"] == 0
    assert focus_calls == [["VUAG"]]
    assert plan_calls == []
    assert len(provider.calls) == 1  # LLM NOT called until c3 is also resolved!

    # Second resume: reject c3 -> records user_rejected for c3 and THEN calls LLM with all 3 observations
    st_2 = AgentState.from_checkpoint_dict(checkpoints[-1])
    final = runtime.resume(
        st_2,
        decision="reject",
        rejection_reason="暂不保存计划",
        current_poll=_sample_poll(),
        on_checkpoint=lambda st: checkpoints.append(st.to_checkpoint_dict()),
    )
    assert final["status"] == "completed"
    assert final["pending_approval"] is None
    assert final["pending_approval_queue_size"] == 0
    assert focus_calls == [["VUAG"]]
    assert plan_calls == []
    assert len(provider.calls) == 2

    # Verify all 3 tool_call_ids have matching role="tool" observations in the resumed LLM call
    tool_msgs = [m for m in provider.calls[1] if m.get("role") == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"c1", "c2", "c3"}
    c3_msg = next(m for m in tool_msgs if m["tool_call_id"] == "c3")
    assert "user_rejected" in c3_msg["content"]
