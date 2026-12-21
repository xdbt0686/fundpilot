"""Tests for M5.5: proactive autonomous monitor agent, v3 SSE streaming, and API security guards."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from fundpilot.agent.event_agent import EventAgent
from fundpilot.agent.runtime import AgentRuntime
from fundpilot.agent.tools import build_default_registry
from fundpilot.api.security import SlidingWindowRateLimiter
from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager
from fundpilot.llm.provider import BaseLLMProvider, LLMResponse, TokenUsage, ToolCallRequest
from fundpilot.monitor.loop import investigate_monitor_events


class _ScriptedProvider(BaseLLMProvider):
    provider_name = "mock"
    model = "mock-m55"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not self._responses:
            return LLMResponse(content="Done.", usage=TokenUsage(20, 10, 30))
        return self._responses.pop(0)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        yield "ok"


def test_proactive_monitor_dispatches_autonomous_agent_on_high_severity():
    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(id="m1", name="poll", arguments={}),
                    ToolCallRequest(id="m2", name="profile", arguments={"ticker": "VUAG"}),
                ],
                usage=TokenUsage(80, 25, 105),
            ),
            LLMResponse(
                content="异动研报：VUAG 今日下跌 -4.20%，建议关注美股科技权重波动并核查仓位集中度。",
                usage=TokenUsage(150, 35, 185),
            ),
        ]
    )
    runtime = AgentRuntime(provider=provider, registry=build_default_registry(), max_steps=4)
    poll = {
        "polled_at": "2026-12-21T18:00:00+00:00",
        "data": {"VUAG": {"price": 96.0, "daily_change_pct": -4.2}},
    }
    trigger_high = {
        "events": [
            {
                "severity": "critical",
                "ticker": "VUAG",
                "title": "Large Drop",
                "message": "VUAG fell -4.20%",
            }
        ],
        "market_summary": {"down_count": 1, "up_count": 0, "flat_count": 0},
    }

    res = investigate_monitor_events(
        poll,
        trigger_high,
        watchlist=["VUAG"],
        runtime=runtime,
        db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"),
    )
    assert res["mode"] == "proactive_agent"
    assert res["steps"] == 2
    assert set(res["tools_used"]) == {"poll", "profile"}
    assert "-4.20%" in res["ai_text"]

    # Info-only heartbeat falls back cleanly to single-turn EventAgent
    trigger_low = {
        "events": [{"severity": "info", "ticker": None, "title": "Heartbeat", "message": "Routine check"}],
        "market_summary": {"down_count": 0, "up_count": 0, "flat_count": 1},
    }
    fallback_agent = EventAgent(llm_fn=lambda _s, _u: "Routine market heartbeat summary.")
    res_low = investigate_monitor_events(
        poll,
        trigger_low,
        watchlist=["VUAG"],
        runtime=runtime,
        event_agent=fallback_agent,
    )
    assert res_low["mode"] == "monitor"
    assert "heartbeat" in res_low["ai_text"].lower()


def test_agent_v3_sse_stream_endpoint():
    provider = _ScriptedProvider(
        [
            LLMResponse(
                tool_calls=[ToolCallRequest(id="s1", name="profile", arguments={"ticker": "XNAQ"})],
                usage=TokenUsage(70, 20, 90),
            ),
            LLMResponse(
                content="XNAQ（ISIN IE00BMFKG444）追踪纳斯达克 100 指数，年化费率 0.20%。",
                usage=TokenUsage(120, 30, 150),
            ),
        ]
    )
    runtime = AgentRuntime(provider=provider, registry=build_default_registry())
    app = create_app(
        db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"),
        agent_runtime=runtime,
    )
    fake_poll = {"polled_at": "2026-12-21T18:00:00+00:00", "data": {"XNAQ": {"price": 45.0, "daily_change_pct": 0.6}}}

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        TestClient(app) as client,
        client.stream(
            "POST",
            "/api/agent/stream",
            json={"question": "介绍一下 XNAQ 的费率和追踪指数", "lang": "zh"},
        ) as resp,
    ):
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))

    types = [e["type"] for e in events]
    assert "agent_start" in types
    assert "reasoning_done" in types
    assert "tool_start" in types
    assert "tool_done" in types
    assert "final" in types
    assert types[-1] == "done"
    done_ev = events[-1]
    assert done_ev["mode"] == "agent_v3"
    assert done_ev["usage"]["total_tokens"] == 240


def test_write_token_guard_and_rate_limiter(monkeypatch: pytest.MonkeyPatch):
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    limiter.check("agent:127.0.0.1")
    limiter.check("agent:127.0.0.1")
    with pytest.raises(HTTPException) as exc_info:
        limiter.check("agent:127.0.0.1")
    assert exc_info.value.status_code == 429

    monkeypatch.setenv("FUNDPILOT_API_TOKEN", "secret-local-token")
    app = create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))
    with TestClient(app) as client:
        unauth = client.post(
            "/api/agent/memories",
            json={"memory_key": "k1", "category": "preference", "content": "Prefer low-cost ETFs"},
        )
        assert unauth.status_code == 401

        auth_ok = client.post(
            "/api/agent/memories",
            headers={"X-FundPilot-Token": "secret-local-token"},
            json={"memory_key": "k1", "category": "preference", "content": "Prefer low-cost ETFs"},
        )
        assert auth_ok.status_code == 200

        bearer_ok = client.delete(
            f"/api/agent/memories/{auth_ok.json()['memory']['id']}",
            headers={"Authorization": "Bearer secret-local-token"},
        )
        assert bearer_ok.status_code == 200


def test_agent_trajectory_eval_suite_v3_beats_v2():
    from evals.agent_trajectory_eval import run_trajectory_eval

    res = run_trajectory_eval()
    assert res["total_cases"] == 25
    assert res["v3_completion_rate"] == 1.0
    assert res["v3_completion_rate"] > res["v2_completion_rate"]
    assert res["v3_avg_steps"] >= 2.0
