"""Tests for 3-layer Agent (Planner, Executor, Critic, Orchestrator) using mock LLMs."""

from __future__ import annotations

import json

from fundpilot.agent.critic import rule_based_check
from fundpilot.agent.executor import Executor
from fundpilot.agent.orchestrator import Orchestrator
from fundpilot.agent.planner import Planner, SubTask


def test_planner_parses_json_and_appends_synthesize():
    def fake_llm(_sys: str, _user: str) -> str:
        return json.dumps(
            [{"id": 0, "task": "Check overlap", "tool": "overlap", "args": {}, "depends_on": []}]
        )

    tasks = Planner(llm_fn=fake_llm).plan("overlap?", ["VUAG", "CSP1"], lang="en")
    assert len(tasks) == 2
    assert tasks[0].tool == "overlap"
    assert tasks[1].tool == "synthesize"
    assert tasks[1].depends_on == [0]


def test_planner_falls_back_on_invalid_json():
    tasks = Planner(llm_fn=lambda _s, _u: "not json at all").plan("hello", ["VUAG"])
    assert [t.tool for t in tasks] == ["poll", "synthesize"]


def test_critic_rule_check_catches_direction_contradiction_bilingual():
    raw_data = {"task_0_poll": {"data": {"VUAG": {"daily_change_pct": 2.1}}}}
    assert rule_based_check("VUAG 今日下跌明显", raw_data)
    assert rule_based_check("VUAG fell sharply today", raw_data)
    assert not rule_based_check("VUAG 今日上涨 +2.1%", raw_data)


def test_orchestrator_retries_on_critic_rejection_and_caches_tools():
    calls = {"executor": 0, "synth": 0, "critic": 0}

    def fake_llm(sys_prompt: str, _user_prompt: str) -> str:
        if "task planner" in sys_prompt.lower():
            return json.dumps(
                [
                    {"id": 0, "task": "Get prices", "tool": "poll", "args": {}, "depends_on": []},
                    {"id": 1, "task": "Combine", "tool": "synthesize", "args": {}, "depends_on": [0]},
                ]
            )
        if "executing one subtask" in sys_prompt.lower():
            calls["executor"] += 1
            return "VUAG rose +1.8% today."
        if "synthesize the results" in sys_prompt.lower():
            calls["synth"] += 1
            return "VUAG fell today." if calls["synth"] == 1 else "VUAG rose +1.8% today."
        if "fact-checker" in sys_prompt.lower():
            calls["critic"] += 1
            return json.dumps({"valid": True, "issues": [], "hint": ""})
        return "ok"

    poll = {"polled_at": "2026-01-01T10:00:00+00:00", "data": {"VUAG": {"daily_change_pct": 1.8}}}
    orch = Orchestrator(max_retries=2, llm_fn=fake_llm)
    result = orch.run("How is VUAG?", current_poll=poll, watchlist=["VUAG"], lang="en")

    assert result["critic_passed"] is True
    assert result["attempts"] == 2
    assert calls["executor"] == 1  # cached on retry — did not re-run subtask LLM!
    assert calls["synth"] == 2
    assert "rose +1.8%" in result["final_answer"]


def test_executor_respects_topological_dependencies():
    tasks = [
        SubTask(1, "Combine", "synthesize", {}, [0]),
        SubTask(0, "Check overlap", "overlap", {}, []),
    ]
    res = Executor(llm_fn=lambda _s, _u: "interpreted").execute(
        tasks=tasks,
        question="test",
        current_poll={"data": {}},
        watchlist=["VUAG", "CSP1"],
    )
    assert [r["id"] for r in res["subtask_results"]] == [0, 1]
    assert res["final_answer"] == "interpreted"
