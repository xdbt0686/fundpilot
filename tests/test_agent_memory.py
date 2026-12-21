"""Tests for M5.4: short-term thread compression, long-term profile memory extraction, & recall API."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from fundpilot.agent.memory import (
    compress_thread_messages,
    extract_user_memories,
    format_memory_context,
    rank_relevant_memories,
)
from fundpilot.agent.runtime import AgentRuntime
from fundpilot.agent.tools import build_default_registry
from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager
from fundpilot.llm.provider import BaseLLMProvider, LLMResponse, TokenUsage
from fundpilot.rag.embedder import HashingDenseEmbedder


class _RecordingProvider(BaseLLMProvider):
    provider_name = "mock"
    model = "mock-mem-v3"

    def __init__(self) -> None:
        self.recorded_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.recorded_messages.append([dict(m) for m in messages])
        return LLMResponse(
            content=f"Turn {len(self.recorded_messages)} grounded answer.",
            usage=TokenUsage(80, 20, 100),
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        yield "ok"


def test_short_term_thread_compression_preserves_tool_message_pairing():
    history: list[dict[str, Any]] = [
        {"role": "system", "content": "old system"},
        {"role": "user", "content": "Q1: Check VUAG"},
        {"role": "assistant", "content": "VUAG is S&P 500 UCITS ETF."},
        {"role": "user", "content": "Q2: Check XNAQ"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "profile", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "profile", "content": '{"isin": "IE00BMFKG444"}'},
        {"role": "assistant", "content": "XNAQ tracks Nasdaq 100."},
        {"role": "user", "content": "Q3: Compare them"},
        {"role": "assistant", "content": "VUAG TER 0.07% vs XNAQ 0.20%."},
    ]

    compressed = compress_thread_messages(history, max_recent_messages=4)
    # System message stripped; summary message prepended; no orphaned tool message at start of recent window
    assert all(m["role"] != "system" for m in compressed)
    assert "[Earlier Conversation Summary]" in compressed[0]["content"]
    assert compressed[1]["role"] != "tool"
    assert "Q3: Compare them" in compressed[-2]["content"]


def test_long_term_memory_extraction_and_hybrid_recall():
    text = "我用的是英国 Stocks & Shares ISA 账户，风险偏好稳健为主，每月定投 £500，计划长期 10 年。记住：优先选择低费率累积型 UCITS ETF。"
    extracted = extract_user_memories(text)
    keys = {m.memory_key for m in extracted}

    assert "account_type" in keys
    assert "risk_tolerance" in keys
    assert "monthly_dca_budget" in keys
    assert "investment_horizon" in keys
    assert any(k.startswith("preference_") for k in keys)

    # Verify recall always includes core profile/constraint memories + ranks preferences by query
    all_mems = [
        {"memory_key": "account_type", "category": "profile", "content": "UK Stocks & Shares ISA", "confidence": 0.95},
        {"memory_key": "pref_1", "category": "preference", "content": "Avoid high-fee active mutual funds", "confidence": 1.0},
        {"memory_key": "pref_2", "category": "preference", "content": "Prefer accumulating low-TER UCITS ETFs like VUAG", "confidence": 1.0},
    ]
    recalled = rank_relevant_memories(
        "Which accumulating UCITS ETF has the lowest TER?",
        all_mems,
        embedder=HashingDenseEmbedder(dim=128),
        top_k=2,
    )
    assert recalled[0]["memory_key"] == "account_type"
    assert recalled[1]["memory_key"] == "pref_2"
    formatted = format_memory_context(recalled)
    assert "[profile]" in formatted
    assert "[preference]" in formatted


def test_multiturn_continuity_and_cross_thread_memory_api():
    provider = _RecordingProvider()
    runtime = AgentRuntime(provider=provider, registry=build_default_registry())
    app = create_app(
        db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"),
        agent_runtime=runtime,
    )
    fake_poll = {"polled_at": "2026-12-21T17:50:00+00:00", "data": {"VUAG": {"price": 100.0, "daily_change_pct": 0.4}}}

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        TestClient(app) as client,
    ):
        # Turn 1: User states ISA + £500 DCA -> auto-extracted into long-term memory
        r1 = client.post(
            "/api/agent/run",
            json={"question": "我是英国 ISA 账户，每月定投 £500，帮我看看 VUAG。"},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        thread_1 = b1["thread_id"]
        assert len(b1["saved_memories"]) >= 2

        # Turn 2 (same thread_id): multi-turn continuity includes Turn 1 user/assistant history
        r2 = client.post(
            "/api/agent/run",
            json={"question": "把刚才提到的标的换成 XNAQ 呢？", "thread_id": thread_1},
        )
        assert r2.status_code == 200
        turn2_msgs = provider.recorded_messages[1]
        assert any("帮我看看 VUAG" in str(m.get("content", "")) for m in turn2_msgs)

        # Turn 3 (BRAND NEW thread): long-term ISA & £500 DCA memory is automatically recalled into system prompt!
        r3 = client.post(
            "/api/agent/run",
            json={"question": "这个月该怎么分配资金？"},
        )
        assert r3.status_code == 200
        assert r3.json()["thread_id"] != thread_1
        turn3_sys = provider.recorded_messages[2][0]["content"]
        assert "UK Stocks & Shares ISA" in turn3_sys
        assert "500 GBP" in turn3_sys

        # Transparent Memory Management CRUD API
        list_resp = client.get("/api/agent/memories")
        assert list_resp.status_code == 200
        mems = list_resp.json()["memories"]
        assert len(mems) >= 2

        add_resp = client.post(
            "/api/agent/memories",
            json={"memory_key": "sector_cap", "category": "constraint", "content": "Max 35% US tech exposure"},
        )
        assert add_resp.status_code == 200
        mem_id = add_resp.json()["memory"]["id"]

        del_resp = client.delete(f"/api/agent/memories/{mem_id}")
        assert del_resp.status_code == 200
        assert client.delete(f"/api/agent/memories/{mem_id}").status_code == 404
