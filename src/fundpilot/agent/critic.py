"""Critic layer: verifies synthesized answers against raw market data via rules + LLM."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fundpilot.llm.client import ask_llm
from fundpilot.llm.prompts import build_critic_prompt, get_critic_system
from fundpilot.utils.json_extract import extract_json_object

logger = logging.getLogger(__name__)
LLMCallable = Callable[[str, str], str]

_UP_KEYWORDS = ("上涨", "涨幅", "走强", "上行", "rose", "rallied", "gained", "climbed", "higher")
_DOWN_KEYWORDS = ("下跌", "跌幅", "走弱", "下行", "fell", "dropped", "declined", "slipped", "lower")
_CITATION_TAG_RE = re.compile(r"\[(\d+)\]")


def check_citations(answer: str, raw_data: dict[str, Any]) -> list[str]:
    """Verify inline citation tags like [1], [2] exist in retrieved news_rag passages."""
    max_citation = 0
    has_rag_output = False
    for tool_output in raw_data.values():
        if isinstance(tool_output, dict) and isinstance(tool_output.get("hits"), list):
            has_rag_output = True
            max_citation = max(max_citation, len(tool_output["hits"]))

    if not has_rag_output:
        return []

    cited_nums = sorted({int(m) for m in _CITATION_TAG_RE.findall(answer)})
    invalid = [n for n in cited_nums if n < 1 or n > max_citation]
    if not invalid:
        return []
    return [
        f"回答引用了不存在的证据编号 {invalid}（实际检索命中 {max_citation} 条证据）"
    ]


@dataclass
class CriticVerdict:
    valid: bool
    issues: list[str] = field(default_factory=list)
    hint: str = ""


def rule_based_check(answer: str, raw_data: dict[str, Any]) -> list[str]:
    """Fast deterministic check for obvious directional contradictions (bilingual)."""
    issues: list[str] = []
    answer_lower = answer.lower()

    for tool_output in raw_data.values():
        if not isinstance(tool_output, dict):
            continue
        data = tool_output.get("data")
        if not isinstance(data, dict):
            continue

        for ticker, item in data.items():
            if not isinstance(item, dict):
                continue
            pct = item.get("daily_change_pct")
            if pct is None or ticker not in answer:
                continue
            try:
                pct_val = float(pct)
            except (TypeError, ValueError):
                continue

            rose_mentioned = any(kw in answer_lower for kw in _UP_KEYWORDS)
            fell_mentioned = any(kw in answer_lower for kw in _DOWN_KEYWORDS)

            if pct_val > 0.5 and fell_mentioned and not rose_mentioned:
                issues.append(f"{ticker} 今日实际上涨 {pct_val:+.2f}%，但回答描述为下跌")
            elif pct_val < -0.5 and rose_mentioned and not fell_mentioned:
                issues.append(f"{ticker} 今日实际下跌 {pct_val:+.2f}%，但回答描述为上涨")

    return issues + check_citations(answer, raw_data)


class Critic:
    """Two-stage fact-checker combining fast rule checks and LLM verification."""

    def __init__(self, llm_fn: LLMCallable = ask_llm) -> None:
        self._llm = llm_fn

    def verify(
        self,
        question: str,
        answer: str,
        raw_data: dict[str, Any],
        lang: str = "zh",
    ) -> CriticVerdict:
        rule_issues = rule_based_check(answer, raw_data)
        llm_issues: list[str] = []
        hint = ""

        try:
            raw_text = self._llm(
                get_critic_system(lang),
                build_critic_prompt(question, answer, raw_data, lang=lang),
            )
            parsed = extract_json_object(raw_text)
            if parsed is not None:
                llm_valid = bool(parsed.get("valid", True))
                llm_issues = [str(i) for i in (parsed.get("issues") or []) if str(i).strip()]
                hint = str(parsed.get("hint") or "").strip()
                if not llm_valid and not llm_issues:
                    llm_issues.append("LLM critic flagged answer inconsistency")
                if not llm_valid and not hint:
                    hint = (
                        "Re-check raw data and revise your synthesis."
                        if lang == "en"
                        else "请重新检查原始数据后重新综合回答。"
                    )
            else:
                logger.warning("Critic LLM output could not be parsed as JSON; using rule check only")
        except Exception as exc:
            logger.warning("Critic LLM call failed; falling back to rule check: %s", exc)

        all_issues = rule_issues + llm_issues
        is_valid = len(all_issues) == 0

        if all_issues:
            logger.info("Critic found %d issue(s): %s", len(all_issues), all_issues)
        else:
            logger.info("Critic verification passed.")

        default_hint = (
            ("Fix the following issues: " + "; ".join(all_issues))
            if lang == "en"
            else ("以下问题需修正：" + "；".join(all_issues))
        )
        return CriticVerdict(
            valid=is_valid,
            issues=all_issues,
            hint=hint or (default_hint if all_issues else ""),
        )
