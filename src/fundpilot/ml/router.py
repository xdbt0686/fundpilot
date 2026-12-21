"""Intent router combining PyTorch classifier with regex fallback and tool precomputation."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

INTENT_OVERLAP = "overlap"
INTENT_COMPARE = "compare"
INTENT_PORTFOLIO = "portfolio"
INTENT_ASK = "ask"

_OVERLAP_PATTERNS = [
    r"重叠",
    r"overlap",
    r"重复",
    r"持仓.*相同",
    r"是否.*一样",
    r"重合",
    r"雷同",
    r"一样.*吗",
    r"差不多.*东西",
    r"duplicate",
    r"redundan",
]

_COMPARE_PATTERNS = [
    r"对比",
    r"比较",
    r"compare",
    r"区别",
    r"差异",
    r"差别",
    r"vs\.?",
    r"versus",
    r"和.*哪个",
    r"哪个更好",
    r"优劣",
    r"更适合",
]

_PORTFOLIO_PATTERNS = [
    r"组合",
    r"portfolio",
    r"配置",
    r"权重",
    r"仓位",
    r"分散",
    r"整体",
    r"全部.*etf",
    r"所有.*etf",
    r"总体",
    r"allocation",
    r"diversif",
]

MODEL_CONFIDENCE_THRESHOLD = 0.60


def _matches_any(text: str, patterns: list[str]) -> bool:
    lower = text.lower()
    return any(re.search(pattern, lower) for pattern in patterns)


def extract_tickers(text: str, known_tickers: list[str] | None) -> list[str]:
    """Extract known tickers mentioned in text, avoiding false substrings inside English words."""
    if not text or not known_tickers:
        return []
    upper = text.upper()
    found: list[str] = []
    for raw in known_tickers:
        ticker = raw.upper().strip()
        if not ticker:
            continue
        # Match surrounded by non-ASCII-alphanumeric boundaries so Chinese text like 'VUAG和CSP1' works
        pattern = rf"(?<![A-Z0-9]){re.escape(ticker)}(?![A-Z0-9])"
        if re.search(pattern, upper):
            found.append(ticker)
    return found


def rule_based_intent(question: str) -> str:
    """Pure regex fallback returning one of the 4 intent labels."""
    if _matches_any(question, _OVERLAP_PATTERNS):
        return INTENT_OVERLAP
    if _matches_any(question, _COMPARE_PATTERNS):
        return INTENT_COMPARE
    if _matches_any(question, _PORTFOLIO_PATTERNS):
        return INTENT_PORTFOLIO
    return INTENT_ASK


def classify_intent(
    question: str,
    known_tickers: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Classify user question intent using ML classifier first, falling back to regex rules."""
    mentioned = extract_tickers(question, known_tickers)

    try:
        from fundpilot.ml.classifier import get_classifier

        clf = get_classifier()
        if clf.available:
            ml_intent, confidence = clf.predict(question)
            if confidence >= MODEL_CONFIDENCE_THRESHOLD:
                logger.debug("ML intent=%s (conf=%.2f) for %r", ml_intent, confidence, question)
                return ml_intent, mentioned
            logger.debug(
                "ML conf=%.2f < %.2f, falling back to regex for %r",
                confidence,
                MODEL_CONFIDENCE_THRESHOLD,
                question,
            )
    except Exception as exc:
        logger.debug("IntentClassifier unavailable (%s) — using regex fallback", exc)

    return rule_based_intent(question), mentioned


class Router:
    """Routes user questions to analytics tools and prepares extra_context for the LLM."""

    def __init__(self, watchlist: list[str]) -> None:
        self.watchlist = list(dict.fromkeys(t.upper().strip() for t in watchlist if t.strip()))

    def route(
        self,
        question: str,
        current_poll: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        intent, mentioned = classify_intent(question, self.watchlist)
        tickers = mentioned if mentioned else list(self.watchlist)
        extra: dict[str, Any] = {}

        if intent == INTENT_OVERLAP:
            try:
                from fundpilot.analytics.overlap import analyze_watchlist_overlap

                extra["overlap_report"] = analyze_watchlist_overlap(tickers)
            except Exception as exc:
                extra["overlap_error"] = str(exc)

        elif intent == INTENT_COMPARE and len(tickers) >= 2:
            try:
                from fundpilot.analytics.compare import compare_etfs

                extra["compare_result"] = compare_etfs(tickers[0], tickers[1], current_poll)
            except Exception as exc:
                extra["compare_error"] = str(exc)

        elif intent == INTENT_PORTFOLIO:
            try:
                from fundpilot.analytics.portfolio import analyze_portfolio

                extra["portfolio_result"] = analyze_portfolio(tickers, current_poll)
            except Exception as exc:
                extra["portfolio_error"] = str(exc)

        else:
            try:
                from fundpilot.rag.retriever import get_retriever

                ticker_filter = mentioned[0] if len(mentioned) == 1 else None
                retrieval = get_retriever().search(
                    question, top_k=3, ticker=ticker_filter, min_score=0.05
                )
                if retrieval.hits:
                    extra["rag_evidence"] = retrieval.to_dict()
            except Exception as exc:
                logger.debug("RAG enrichment skipped: %s", exc)

        return {
            "intent": intent,
            "tickers": tickers,
            "extra_context": extra,
        }
