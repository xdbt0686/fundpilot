"""Planner layer: decomposes a user question into an ordered list of tool subtasks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fundpilot.llm.client import ask_llm
from fundpilot.llm.prompts import build_planner_prompt, get_planner_system
from fundpilot.utils.json_extract import extract_json_array

logger = logging.getLogger(__name__)
LLMCallable = Callable[[str, str], str]

VALID_TOOLS = frozenset(
    {
        "poll",
        "overlap",
        "compare",
        "portfolio",
        "profile",
        "recommend",
        "alert",
        "history",
        "chart",
        "news_rag",
        "risk_sim",
        "synthesize",
    }
)


@dataclass
class SubTask:
    id: int
    task: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[int] = field(default_factory=list)


def _fallback_plan(question: str, lang: str = "zh") -> list[SubTask]:
    if lang == "en":
        return [
            SubTask(0, "Fetch latest market prices", "poll", {}, []),
            SubTask(1, f"Answer user question: {question}", "synthesize", {}, [0]),
        ]
    return [
        SubTask(0, "获取当前价格数据", "poll", {}, []),
        SubTask(1, f"回答用户问题：{question}", "synthesize", {}, [0]),
    ]


def parse_plan(raw: Any, question: str, lang: str = "zh") -> list[SubTask]:
    """Validate and normalize raw JSON items into a well-formed SubTask plan."""
    if not isinstance(raw, list) or not raw:
        return _fallback_plan(question, lang)

    tasks: list[SubTask] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        tool = str(item.get("tool", "synthesize")).lower().strip()
        if tool not in VALID_TOOLS:
            tool = "synthesize"

        raw_deps = item.get("depends_on", [])
        deps = [
            int(x)
            for x in (raw_deps if isinstance(raw_deps, list) else [])
            if isinstance(x, (int, str)) and str(x).isdigit()
        ]
        tasks.append(
            SubTask(
                id=int(item.get("id", len(tasks))),
                task=str(item.get("task", "Subtask")),
                tool=tool,
                args=item.get("args", {}) if isinstance(item.get("args"), dict) else {},
                depends_on=deps,
            )
        )

    if not tasks:
        return _fallback_plan(question, lang)

    if tasks[-1].tool != "synthesize":
        all_ids = [t.id for t in tasks]
        synth_desc = (
            "Synthesize findings to answer the user's question"
            if lang == "en"
            else "综合以上子任务结果，回答用户问题"
        )
        tasks.append(SubTask(max(all_ids) + 1, synth_desc, "synthesize", {}, all_ids))

    return tasks


class Planner:
    """Uses the LLM to plan 2-4 tool subtasks for a given user question."""

    def __init__(self, llm_fn: LLMCallable = ask_llm) -> None:
        self._llm = llm_fn

    def plan(
        self,
        question: str,
        watchlist: list[str],
        lang: str = "zh",
    ) -> list[SubTask]:
        try:
            raw_text = self._llm(
                get_planner_system(lang),
                build_planner_prompt(question, watchlist, lang=lang),
            )
        except Exception as exc:
            logger.warning("Planner LLM call failed, using fallback plan: %s", exc)
            return _fallback_plan(question, lang)

        parsed = extract_json_array(raw_text)
        if parsed is None:
            logger.warning("Planner JSON extraction failed; using fallback plan")
            return _fallback_plan(question, lang)

        tasks = parse_plan(parsed, question, lang=lang)
        logger.info("Planned %d subtasks for question=%r", len(tasks), question)
        return tasks
