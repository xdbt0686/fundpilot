"""Tests for parallel DAG execution, trace events, and SSE /api/ask/stream."""

from __future__ import annotations

import json
import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from fundpilot.agent.executor import Executor, topological_layers
from fundpilot.agent.orchestrator import Orchestrator
from fundpilot.agent.planner import SubTask
from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager


def _parse_sse_events(raw_body: str) -> list[dict]:
    events = []
    for block in raw_body.split("\n\n"):
        line = block.strip()
        if line.startswith("data:"):
            events.append(json.loads(line[5:].strip()))
    return events


def test_topological_layers_groups_independent_tasks():
    tasks = [
        SubTask(0, "poll", "poll", {}, []),
        SubTask(1, "overlap", "overlap", {}, []),
        SubTask(2, "portfolio", "portfolio", {}, [0]),
        SubTask(3, "synth", "synthesize", {}, [0, 1, 2]),
    ]
    layers = topological_layers(tasks)
    assert [[t.id for t in layer] for layer in layers] == [[0, 1], [2], [3]]


def test_executor_runs_independent_layer_in_parallel():
    tasks = [
        SubTask(0, "task a", "overlap", {}, []),
        SubTask(1, "task b", "portfolio", {}, []),
        SubTask(2, "synth", "synthesize", {}, [0, 1]),
    ]

    def slow_llm(sys_prompt: str, _user: str) -> str:
        if "executing one subtask" in sys_prompt.lower():
            time.sleep(0.15)
            return "subtask ok"
        return "final ok"

    started = time.perf_counter()
    res = Executor(llm_fn=slow_llm, max_workers=4).execute(
        tasks=tasks,
        question="test parallel",
        current_poll={"data": {}},
        watchlist=["VUAG", "CSP1"],
    )
    elapsed = time.perf_counter() - started

    assert res["final_answer"] == "final ok"
    assert res["dag_layers"] == [[0, 1], [2]]
    # Two 150ms tasks running in parallel should finish well under serial 300ms
    assert elapsed < 0.27


def test_orchestrator_emits_streaming_trace_events():
    events: list[dict] = []

    def fake_llm(sys_prompt: str, _user: str) -> str:
        if "task planner" in sys_prompt.lower():
            return json.dumps(
                [
                    {"id": 0, "task": "overlap", "tool": "overlap", "args": {}, "depends_on": []},
                    {"id": 1, "task": "combine", "tool": "synthesize", "args": {}, "depends_on": [0]},
                ]
            )
        if "executing one subtask" in sys_prompt.lower():
            return "Overlap is 97%."
        if "fact-checker" in sys_prompt.lower():
            return json.dumps({"valid": True, "issues": [], "hint": ""})
        return "fallback"

    def fake_stream(_sys: str, _user: str):
        yield "VUAG "
        yield "and CSP1 "
        yield "overlap 97%."

    orch = Orchestrator(max_retries=1, llm_fn=fake_llm)
    result = orch.run(
        "VUAG vs CSP1 overlap?",
        current_poll={"data": {}},
        watchlist=["VUAG", "CSP1"],
        lang="en",
        on_event=events.append,
        stream_fn=fake_stream,
    )

    assert result["critic_passed"] is True
    assert result["final_answer"] == "VUAG and CSP1 overlap 97%."

    types = [ev["type"] for ev in events]
    assert "plan_start" in types
    assert "plan" in types
    assert "subtask_start" in types
    assert "subtask_done" in types
    assert "synth_start" in types
    assert types.count("token") == 3
    assert "critic" in types


def test_sse_stream_fast_mode_and_persists_metrics():
    app = create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))
    fake_poll = {"polled_at": "2026-06-01T10:00:00+00:00", "data": {"VUAG": {"daily_change_pct": 1.0}}}

    def fake_stream(_sys: str, _user: str):
        yield "Hello "
        yield "FundPilot!"

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        patch("fundpilot.agent.event_agent.stream_llm", side_effect=fake_stream),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/api/ask/stream",
            json={"question": "VUAG和CSP1重叠吗？", "lang": "zh", "mode": "fast"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        events = _parse_sse_events(resp.text)
        types = [e["type"] for e in events]
        assert "route" in types
        assert "token" in types
        assert types[-1] == "done"
        assert events[-1]["intent"] == "overlap"
        assert events[-1]["ai_text"] == "Hello FundPilot!"

        metrics = client.get("/api/metrics").json()
        assert metrics["total_runs"] == 1
        assert metrics["by_intent"]["overlap"] == 1

        runs = client.get("/api/runs").json()["runs"]
        assert len(runs) == 1
        assert runs[0]["final_answer"] == "Hello FundPilot!"


def test_sse_stream_agent_mode_persists_critic_status():
    app = create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))
    fake_poll = {"polled_at": "2026-06-01T10:00:00+00:00", "data": {"VUAG": {"daily_change_pct": 1.2}}}

    def fake_orch_run(self, question, current_poll=None, watchlist=None, lang="zh", *, on_event=None, stream_fn=None):
        if on_event:
            on_event({"type": "plan", "plan": ["[0] poll: fetch"], "layers": [[0]]})
            on_event({"type": "token", "delta": "Agent streamed answer."})
            on_event({"type": "critic", "attempt": 1, "valid": True, "issues": [], "hint": ""})
        return {
            "final_answer": "Agent streamed answer.",
            "plan": ["[0] poll: fetch"],
            "dag_layers": [[0]],
            "attempts": 1,
            "critic_passed": True,
        }

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        patch("fundpilot.agent.orchestrator.Orchestrator.run", new=fake_orch_run),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/api/ask/stream",
            json={"question": "Analyze VUAG", "lang": "en", "mode": "agent"},
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert events[-1]["type"] == "done"
        assert events[-1]["critic_passed"] is True

        metrics = client.get("/api/metrics").json()
        assert metrics["critic_runs"] == 1
        assert metrics["critic_pass_rate"] == 1.0
