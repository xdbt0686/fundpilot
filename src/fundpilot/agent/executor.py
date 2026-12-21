"""Executor layer: executes planned subtasks in parallel DAG layers with trace events."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from fundpilot.agent.planner import SubTask
from fundpilot.llm.client import ask_llm, strip_meta_commentary
from fundpilot.llm.prompts import (
    build_executor_prompt,
    build_synthesizer_prompt,
    get_executor_system,
    get_synthesizer_system,
)
from fundpilot.ml.router import extract_tickers

logger = logging.getLogger(__name__)
LLMCallable = Callable[[str, str], str]
StreamLLMCallable = Callable[[str, str], Iterator[str]]
EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class SubTaskResult:
    id: int
    task: str
    tool: str
    tool_output: Any
    interpretation: str
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "tool": self.tool,
            "tool_output": self.tool_output,
            "interpretation": self.interpretation,
            "duration_ms": self.duration_ms,
        }


def topological_layers(tasks: list[SubTask]) -> list[list[SubTask]]:
    """Group subtasks into dependency-respecting execution layers via Kahn's algorithm.

    Tasks within the same layer have no mutual dependencies and can execute concurrently.
    Cyclic or unreferenced tasks fall back cleanly to a trailing layer.
    """
    if not tasks:
        return []

    by_id = {t.id: t for t in tasks}
    in_degree: dict[int, int] = {t.id: 0 for t in tasks}
    dependents: dict[int, list[int]] = {t.id: [] for t in tasks}

    for task in tasks:
        for dep in task.depends_on:
            if dep in by_id and dep != task.id:
                in_degree[task.id] += 1
                dependents[dep].append(task.id)

    current_layer = [t.id for t in tasks if in_degree[t.id] == 0]
    layers: list[list[SubTask]] = []
    seen: set[int] = set()

    while current_layer:
        layer_tasks = [by_id[tid] for tid in current_layer if tid not in seen]
        if not layer_tasks:
            break
        layers.append(layer_tasks)
        next_layer: list[int] = []
        for task in layer_tasks:
            seen.add(task.id)
            for nxt in dependents[task.id]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0 and nxt not in seen:
                    next_layer.append(nxt)
        current_layer = next_layer

    remaining = [t for t in tasks if t.id not in seen]
    if remaining:
        layers.append(remaining)
    return layers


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

    if tool == "news_rag":
        from fundpilot.rag.retriever import get_retriever

        query = str(task.args.get("query") or task.task).strip()
        ticker = str(task.args.get("ticker") or "").upper().strip() or None
        top_k = int(task.args.get("top_k", 5))
        retrieval = get_retriever().search(query, top_k=top_k, ticker=ticker)
        return retrieval.to_dict()

    if tool == "risk_sim":
        from fundpilot.quant.metrics import (
            compute_asset_risk_metrics,
            compute_correlation_matrix,
            compute_log_returns,
            fetch_close_matrix,
        )
        from fundpilot.quant.monte_carlo import (
            simulate_efficient_frontier,
            simulate_garch_t_mc,
        )
        from fundpilot.quant.risk_models import (
            compute_risk_contributions,
            fit_garch_t_params,
            run_stress_tests,
            shrink_covariance,
        )

        raw_tickers = task.args.get("tickers") or extract_tickers(task.task, watchlist) or watchlist[:6]
        tickers = [str(t).upper().strip() for t in raw_tickers if str(t).strip()][:12]
        period = str(task.args.get("period", "1y"))
        n_paths = min(int(task.args.get("n_paths", 50_000)), 200_000)

        prices_df = fetch_close_matrix(tickers, period=period)
        if prices_df.empty or len(prices_df) < 15:
            return {"error": f"Insufficient historical data for {tickers}"}

        log_ret = compute_log_returns(prices_df)
        cols = list(log_ret.columns)
        cov_shrunk = shrink_covariance(log_ret.to_numpy(dtype=float))
        garch_params = fit_garch_t_params(log_ret)

        mc = simulate_garch_t_mc(garch_params, n_paths=n_paths, backend="auto")
        frontier = simulate_efficient_frontier(
            cols, garch_params.mean_daily, cov_shrunk, n_portfolios=30_000, backend="auto"
        )
        return {
            "garch_calibration": garch_params.summary_dict(),
            "monte_carlo": mc.to_dict(),
            "risk_contributions": compute_risk_contributions(
                cols, mc.weights, cov_shrunk, tail_asset_returns=mc.tail_asset_returns
            ),
            "stress_tests": run_stress_tests(cols, mc.weights, cov_shrunk),
            "efficient_frontier": frontier,
            "correlation": compute_correlation_matrix(prices_df),
            "asset_metrics": compute_asset_risk_metrics(prices_df),
        }

    return None


class Executor:
    """Executes DAG layers in parallel, caches non-synthesis results, and emits trace events."""

    def __init__(
        self,
        llm_fn: LLMCallable = ask_llm,
        max_workers: int = 4,
    ) -> None:
        self._llm = llm_fn
        self._max_workers = max(1, max_workers)

    def _run_tool_subtask(
        self,
        task: SubTask,
        current_poll: dict[str, Any],
        watchlist: list[str],
        lang: str,
        emit: EventCallback,
    ) -> tuple[SubTaskResult, Any]:
        started = time.perf_counter()
        emit({"type": "subtask_start", "id": task.id, "tool": task.tool, "task": task.task})

        try:
            tool_output = _run_tool(task, current_poll, watchlist, lang=lang)
        except Exception as exc:
            tool_output = {"error": str(exc)}

        if task.tool == "news_rag" and isinstance(tool_output, dict) and tool_output.get("hits"):
            emit(
                {
                    "type": "rag_hits",
                    "id": task.id,
                    "count": len(tool_output["hits"]),
                    "timings_ms": tool_output.get("timings_ms", {}),
                    "hits": [
                        {
                            "citation": h.get("citation"),
                            "ticker": h.get("ticker"),
                            "title": h.get("title"),
                            "source": h.get("source"),
                            "score": h.get("score"),
                        }
                        for h in tool_output["hits"][:5]
                    ],
                }
            )

        try:
            interp = self._llm(
                get_executor_system(lang),
                build_executor_prompt(task.task, task.tool, tool_output, lang=lang),
            ).strip()
        except Exception as exc:
            interp = f"Interpretation failed: {exc}" if lang == "en" else f"解读失败：{exc}"

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        result = SubTaskResult(
            id=task.id,
            task=task.task,
            tool=task.tool,
            tool_output=tool_output,
            interpretation=interp,
            duration_ms=elapsed_ms,
        )
        emit(
            {
                "type": "subtask_done",
                "id": task.id,
                "tool": task.tool,
                "task": task.task,
                "duration_ms": elapsed_ms,
                "interpretation": interp,
            }
        )
        return result, tool_output

    def _run_synthesize(
        self,
        task: SubTask,
        question: str,
        results: dict[int, SubTaskResult],
        critic_hint: str | None,
        lang: str,
        emit: EventCallback,
        stream_fn: StreamLLMCallable | None,
        attempt: int,
    ) -> SubTaskResult:
        started = time.perf_counter()
        emit({"type": "synth_start", "id": task.id, "attempt": attempt})

        predecessors = [results[dep].to_dict() for dep in task.depends_on if dep in results]
        if not predecessors:
            predecessors = [r.to_dict() for r in results.values() if r.tool != "synthesize"]

        system_prompt = get_synthesizer_system(lang)
        user_prompt = build_synthesizer_prompt(question, predecessors, lang=lang)
        if critic_hint:
            hint_header = (
                "[Previous verification feedback — fix these issues]"
                if lang == "en"
                else "[上一轮审查反馈，请针对性修正]"
            )
            user_prompt += f"\n\n{hint_header}\n{critic_hint}"

        try:
            if stream_fn is not None:
                chunks: list[str] = []
                for delta in stream_fn(system_prompt, user_prompt):
                    chunks.append(delta)
                    emit({"type": "token", "delta": delta, "attempt": attempt})
                answer = strip_meta_commentary("".join(chunks).strip())
            else:
                answer = self._llm(system_prompt, user_prompt).strip()
        except Exception as exc:
            answer = f"Synthesis failed: {exc}" if lang == "en" else f"综合失败：{exc}"

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        emit({"type": "synth_done", "id": task.id, "attempt": attempt, "duration_ms": elapsed_ms})
        return SubTaskResult(task.id, task.task, task.tool, None, answer, duration_ms=elapsed_ms)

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
        on_event: EventCallback | None = None,
        stream_fn: StreamLLMCallable | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        emit: EventCallback = on_event or (lambda _ev: None)
        layers = topological_layers(tasks)
        ordered_tasks = [t for layer in layers for t in layer]

        results: dict[int, SubTaskResult] = dict(cached_results or {})
        raw_data: dict[str, Any] = dict(cached_raw_data or {})

        for layer in layers:
            tool_tasks = [t for t in layer if t.tool != "synthesize" and t.id not in results]
            synth_tasks = [t for t in layer if t.tool == "synthesize"]

            if len(tool_tasks) == 1:
                task = tool_tasks[0]
                logger.info("Executing subtask [%d] %s: %s", task.id, task.tool, task.task)
                res, output = self._run_tool_subtask(task, current_poll, watchlist, lang, emit)
                results[task.id] = res
                raw_data[f"task_{task.id}_{task.tool}"] = output
            elif len(tool_tasks) > 1:
                workers = min(self._max_workers, len(tool_tasks))
                logger.info(
                    "Executing DAG layer of %d subtasks in parallel (workers=%d)",
                    len(tool_tasks),
                    workers,
                )
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_map = {
                        pool.submit(
                            self._run_tool_subtask, task, current_poll, watchlist, lang, emit
                        ): task
                        for task in tool_tasks
                    }
                    for future in as_completed(future_map):
                        task = future_map[future]
                        res, output = future.result()
                        results[task.id] = res
                        raw_data[f"task_{task.id}_{task.tool}"] = output

            for task in synth_tasks:
                logger.info("Synthesizing subtask [%d]: %s", task.id, task.task)
                results[task.id] = self._run_synthesize(
                    task, question, results, critic_hint, lang, emit, stream_fn, attempt
                )

        final_answer = ""
        for task in reversed(ordered_tasks):
            if task.tool == "synthesize" and task.id in results:
                final_answer = results[task.id].interpretation
                break

        if not final_answer:
            final_answer = "\n\n".join(
                f"**{r.task}**\n{r.interpretation}" for r in results.values() if r.interpretation
            )

        ordered_results = [results[t.id].to_dict() for t in ordered_tasks if t.id in results]
        return {
            "final_answer": final_answer,
            "subtask_results": ordered_results,
            "raw_data": raw_data,
            "dag_layers": [[t.id for t in layer] for layer in layers],
            "_results_map": results,
        }
