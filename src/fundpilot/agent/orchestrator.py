"""3-layer AI Agent controller: Planner -> parallel DAG Executor -> Critic with tracing."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

from fundpilot.agent.critic import Critic
from fundpilot.agent.executor import EventCallback, Executor, topological_layers
from fundpilot.agent.planner import Planner
from fundpilot.config import load_watchlist, utc_now_iso
from fundpilot.llm.client import ask_llm
from fundpilot.monitor.poller import get_fresh_or_poll

logger = logging.getLogger(__name__)
LLMCallable = Callable[[str, str], str]
StreamLLMCallable = Callable[[str, str], Iterator[str]]


class Orchestrator:
    """Coordinates planning, parallel DAG execution, and fact-checking with trace events."""

    def __init__(
        self,
        max_retries: int = 2,
        llm_fn: LLMCallable = ask_llm,
        planner: Planner | None = None,
        executor: Executor | None = None,
        critic: Critic | None = None,
    ) -> None:
        self.max_retries = max(0, max_retries)
        self.planner = planner or Planner(llm_fn=llm_fn)
        self.executor = executor or Executor(llm_fn=llm_fn)
        self.critic = critic or Critic(llm_fn=llm_fn)

    def run(
        self,
        question: str,
        current_poll: dict[str, Any] | None = None,
        watchlist: list[str] | None = None,
        lang: str = "zh",
        *,
        on_event: EventCallback | None = None,
        stream_fn: StreamLLMCallable | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        emit: EventCallback = on_event or (lambda _ev: None)

        resolved_watchlist = watchlist or load_watchlist()
        poll = current_poll if current_poll is not None else self._poll_now(resolved_watchlist)

        logger.info("Orchestrator started | lang=%s | question=%r", lang, question)
        emit({"type": "plan_start", "question": question})
        tasks = self.planner.plan(question, resolved_watchlist, lang=lang)
        plan = [f"[{t.id}] {t.tool}: {t.task}" for t in tasks]
        layers = [[t.id for t in layer] for layer in topological_layers(tasks)]
        emit({"type": "plan", "plan": plan, "layers": layers})

        critic_hint: str | None = None
        exec_result: dict[str, Any] = {}
        cached_results = None
        cached_raw_data = None
        critic_passed = False
        attempts = 0

        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            logger.info("Orchestrator attempt %d/%d", attempt, self.max_retries + 1)

            exec_result = self.executor.execute(
                tasks=tasks,
                question=question,
                current_poll=poll,
                watchlist=resolved_watchlist,
                critic_hint=critic_hint,
                lang=lang,
                cached_results=cached_results,
                cached_raw_data=cached_raw_data,
                on_event=emit,
                stream_fn=stream_fn,
                attempt=attempt,
            )

            cached_results = {
                tid: res
                for tid, res in exec_result.get("_results_map", {}).items()
                if res.tool != "synthesize"
            }
            cached_raw_data = exec_result.get("raw_data", {})

            verdict = self.critic.verify(
                question=question,
                answer=exec_result["final_answer"],
                raw_data=exec_result["raw_data"],
                lang=lang,
            )
            emit(
                {
                    "type": "critic",
                    "attempt": attempt,
                    "valid": verdict.valid,
                    "issues": verdict.issues,
                    "hint": verdict.hint,
                }
            )
            if verdict.valid:
                critic_passed = True
                break

            if attempt <= self.max_retries:
                critic_hint = verdict.hint
                logger.info("Critic rejected answer; retrying with hint.")
                emit({"type": "retry", "next_attempt": attempt + 1, "hint": critic_hint})
            else:
                logger.warning("Max retries reached; returning latest synthesis.")

        latency_ms = int((time.perf_counter() - started) * 1000)
        return {
            "question": question,
            "final_answer": exec_result.get("final_answer", ""),
            "plan": plan,
            "dag_layers": layers,
            "attempts": attempts,
            "critic_passed": critic_passed,
            "subtask_results": exec_result.get("subtask_results", []),
            "latency_ms": latency_ms,
            "timestamp": utc_now_iso(),
        }

    @staticmethod
    def _poll_now(watchlist: list[str]) -> dict[str, Any]:
        try:
            return get_fresh_or_poll(watchlist)
        except Exception as exc:
            logger.error("Fallback poll failed: %s", exc)
            return {"polled_at": utc_now_iso(), "data": {}}
