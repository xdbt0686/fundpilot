"""Executor layer: executes planned subtasks in topological order with tool dispatch."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fundpilot.agent.planner import SubTask
from fundpilot.llm.client import ask_llm
from fundpilot.llm.prompts import (
    build_executor_prompt,
    build_synthesizer_prompt,
    get_executor_system,
    get_synthesizer_system,
)
from fundpilot.ml.router import extract_tickers

logger = logging.getLogger(__name__)
LLMCallable = Callable[[str, str], str]


@dataclass
class SubTaskResult:
    id: int
    task: str
    tool: str
    tool_output: Any
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "tool": self.tool,
            "tool_output": self.tool_output,
            "interpretation": self.interpretation,
        }


def _topological_order(tasks: list[SubTask]) -> list[SubTask]:
    """Order subtasks respecting depends_on; gracefully falls back to input order on cycles."""
    by_id = {t.id: t for t in tasks}
    in_degree: dict[int, int] = {t.id: 0 for t in tasks}
    dependents: dict[int, list[int]] = {t.id: [] for t in tasks}

    for task in tasks:
        for dep in task.depends_on:
            if dep in by_id and dep != task.id:
                in_degree[task.id] += 1
                dependents[dep].append(task.id)

    queue = [t.id for t in tasks if in_degree[t.id] == 0]
    ordered: list[SubTask] = []
    seen = set()

    while queue:
        tid = queue.pop(0)
        if tid in seen:
            continue
        seen.add(tid)
        ordered.append(by_id[tid])
        for nxt in dependents[tid]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    # Append any cyclic/unresolved items in original order
    for task in tasks:
        if task.id not in seen:
            ordered.append(task)
    return ordered


def _resolve_single_ticker(task: SubTask, watchlist: list[str]) -> str:
    explicit = str(task.args.get("ticker") or "").upper().strip()
    if explicit:
        return explicit
    found = extract_tickers(task.task, watchlist)
    if found:
        return found[0]
    return watchlist[0] if watchlist else "VUAG"


def _run_tool(
    task: SubTask,
    current_poll: dict[str, Any],
    watchlist: list[str],
    lang: str = "zh",
) -> Any:
    tool = task.tool

    if tool == "poll":
        return current_poll

    if tool == "overlap":
        from fundpilot.analytics.overlap import analyze_watchlist_overlap

        tickers = task.args.get("tickers") or watchlist
        return analyze_watchlist_overlap(tickers)

    if tool == "compare":
        from fundpilot.analytics.compare import compare_etfs

        ta = str(task.args.get("ticker_a") or "").upper().strip()
        tb = str(task.args.get("ticker_b") or "").upper().strip()
        if not ta or not tb:
            found = extract_tickers(task.task, watchlist)
            ta = ta or (found[0] if len(found) > 0 else (watchlist[0] if watchlist else "VUAG"))
            tb = tb or (
                found[1] if len(found) > 1 else (watchlist[1] if len(watchlist) > 1 else "CSP1")
            )
        return compare_etfs(ta, tb, current_poll)

    if tool == "portfolio":
        from fundpilot.analytics.portfolio import analyze_portfolio

        tickers = task.args.get("tickers") or watchlist
        return analyze_portfolio(tickers, current_poll)

    if tool == "profile":
        from fundpilot.data.static_provider import get_etf_profile

        ticker = _resolve_single_ticker(task, watchlist)
        return get_etf_profile(ticker) or {"error": f"Profile not found for {ticker}"}

    if tool == "recommend":
        from fundpilot.rules.recommendation_rules import evaluate_all

        return evaluate_all(current_poll, lang=lang)

    if tool == "alert":
        from fundpilot.rules.trigger_rules import evaluate_triggers

        return evaluate_triggers(current_poll)

    if tool == "history":
        from fundpilot.analytics.chart import get_history_summary

        ticker = _resolve_single_ticker(task, watchlist)
        period = str(task.args.get("period", "3mo"))
        return get_history_summary(ticker, period=period)

    if tool == "chart":
        from fundpilot.analytics.chart import get_history_summary, plot_kline

        ticker = _resolve_single_ticker(task, watchlist)
        period = str(task.args.get("period", "3mo"))
        summary = get_history_summary(ticker, period=period)
        try:
            path = plot_kline(ticker, period=period, show=False, save=True)
            summary["chart_saved"] = str(path) if path else None
        except Exception as exc:
            summary["chart_error"] = str(exc)
        return summary

    return None


class Executor:
    """Runs planned subtasks in topological order, caching tool outputs across critic retries."""

    def __init__(self, llm_fn: LLMCallable = ask_llm) -> None:
        self._llm = llm_fn

    def execute(
        self,
        tasks: list[SubTask],
        question: str,
        current_poll: dict[str, Any],
        watchlist: list[str],
        *,
        critic_hint: str | None = None,
        lang: str = "zh",
        cached_results: dict[int, SubTaskResult] | None = None,
        cached_raw_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ordered_tasks = _topological_order(tasks)
        results: dict[int, SubTaskResult] = dict(cached_results or {})
        raw_data: dict[str, Any] = dict(cached_raw_data or {})

        for task in ordered_tasks:
            logger.info("Executing subtask [%d] %s: %s", task.id, task.tool, task.task)

            if task.tool == "synthesize":
                predecessors = [
                    results[dep].to_dict() for dep in task.depends_on if dep in results
                ]
                if not predecessors:
                    predecessors = [r.to_dict() for r in results.values() if r.tool != "synthesize"]

                user_prompt = build_synthesizer_prompt(question, predecessors, lang=lang)
                if critic_hint:
                    hint_header = (
                        "[Previous verification feedback — fix these issues]"
                        if lang == "en"
                        else "[上一轮审查反馈，请针对性修正]"
                    )
                    user_prompt += f"\n\n{hint_header}\n{critic_hint}"

                try:
                    answer = self._llm(get_synthesizer_system(lang), user_prompt).strip()
                except Exception as exc:
                    answer = f"Synthesis failed: {exc}" if lang == "en" else f"综合失败：{exc}"

                results[task.id] = SubTaskResult(task.id, task.task, task.tool, None, answer)
                continue

            # Reuse already-completed non-synthesize tool results on retry cycles
            if task.id in results:
                continue

            try:
                tool_output = _run_tool(task, current_poll, watchlist, lang=lang)
            except Exception as exc:
                tool_output = {"error": str(exc)}

            raw_data[f"task_{task.id}_{task.tool}"] = tool_output

            try:
                interp = self._llm(
                    get_executor_system(lang),
                    build_executor_prompt(task.task, task.tool, tool_output, lang=lang),
                ).strip()
            except Exception as exc:
                interp = f"Interpretation failed: {exc}" if lang == "en" else f"解读失败：{exc}"

            results[task.id] = SubTaskResult(task.id, task.task, task.tool, tool_output, interp)

        final_answer = ""
        for task in reversed(ordered_tasks):
            if task.tool == "synthesize" and task.id in results:
                final_answer = results[task.id].interpretation
                break

        if not final_answer:
            final_answer = "\n\n".join(
                f"**{r.task}**\n{r.interpretation}" for r in results.values() if r.interpretation
            )

        return {
            "final_answer": final_answer,
            "subtask_results": [r.to_dict() for r in results.values()],
            "raw_data": raw_data,
            "_results_map": results,
        }
