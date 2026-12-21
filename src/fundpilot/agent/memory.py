"""Dual-layer Agent memory: short-term thread compression + long-term profile/preference recall."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from fundpilot.rag.bm25 import tokenize_financial
from fundpilot.rag.embedder import BaseEmbedder


@dataclass(frozen=True)
class ExtractedMemory:
    """Structured long-term investor fact extracted from a user turn."""

    memory_key: str
    category: str  # "profile" | "constraint" | "preference" | "decision"
    content: str
    confidence: float = 0.9


# ── Short-Term Working Memory (Sliding Window + Summary Compression) ──────────


def _estimate_messages_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def _extractive_conversation_summary(older_messages: list[dict[str, Any]], max_chars: int = 1200) -> str:
    """Fast deterministic summary of older thread turns preserving key questions & conclusions."""
    bullets: list[str] = []
    for m in older_messages:
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            snippet = content.replace("\n", " ")[:180]
            bullets.append(f"- User asked: {snippet}")
        elif role == "assistant" and not m.get("tool_calls"):
            snippet = content.replace("\n", " ")[:240]
            bullets.append(f"- Agent concluded: {snippet}")
    joined = "\n".join(bullets)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return f"[Earlier Conversation Summary]\n{joined}" if joined else ""


def compress_thread_messages(
    prior_messages: list[dict[str, Any]],
    *,
    max_recent_messages: int = 8,
    max_total_chars: int = 10_000,
    summarizer_fn: Callable[[list[dict[str, Any]]], str] | None = None,
) -> list[dict[str, Any]]:
    """Keep recent turns intact while compressing older turns into a concise context summary.

    Preserves message invariants by never cutting between an assistant tool-call turn and its
    subsequent `tool` observation messages.
    """
    non_system = [dict(m) for m in prior_messages if m.get("role") != "system"]
    if not non_system:
        return []

    if len(non_system) <= max_recent_messages and _estimate_messages_chars(non_system) <= max_total_chars:
        return non_system

    # Find a clean split boundary that never orphans a `tool` observation from its `assistant` call
    split_idx = max(0, len(non_system) - max_recent_messages)
    while split_idx > 0 and non_system[split_idx].get("role") == "tool":
        split_idx -= 1

    # If still over char budget, advance split to next clean user boundary
    recent = non_system[split_idx:]
    while len(recent) > 2 and _estimate_messages_chars(recent) > max_total_chars:
        split_idx += 1
        while split_idx < len(non_system) - 1 and non_system[split_idx].get("role") == "tool":
            split_idx += 1
        recent = non_system[split_idx:]

    older = non_system[:split_idx]
    if not older:
        return recent

    summary_text = (
        summarizer_fn(older) if summarizer_fn is not None else _extractive_conversation_summary(older)
    )
    if not summary_text.strip():
        return recent

    return [{"role": "assistant", "content": summary_text.strip()}, *recent]


# ── Long-Term Investor Profile & Preference Extraction ────────────────────────

_ACCOUNT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(stocks?\s*&?\s*shares?\s*)?isa\b|免税\s*isa", re.IGNORECASE), "UK Stocks & Shares ISA account"),
    (re.compile(r"\bgia\b|general investment account", re.IGNORECASE), "UK General Investment Account (GIA)"),
    (re.compile(r"\bsipp\b", re.IGNORECASE), "UK SIPP pension account"),
    (re.compile(r"\broth\s+ira\b", re.IGNORECASE), "US Roth IRA account"),
    (re.compile(r"\b401k\b", re.IGNORECASE), "US 401(k) retirement account"),
]

_RISK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"保守|低风险|稳健为主|conservative|low[\s-]risk", re.IGNORECASE), "Conservative / low-drawdown risk tolerance"),
    (re.compile(r"均衡|中等风险|稳健成长|balanced|moderate[\s-]risk", re.IGNORECASE), "Balanced / moderate risk tolerance"),
    (re.compile(r"激进|高风险|进取|aggressive|high[\s-]risk", re.IGNORECASE), "Aggressive / growth-oriented risk tolerance"),
]

_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"英镑|£|\bgbp\b", re.IGNORECASE), "GBP"),
    (re.compile(r"美元|\$|\busd\b", re.IGNORECASE), "USD"),
    (re.compile(r"欧元|€|\beur\b", re.IGNORECASE), "EUR"),
]

_DCA_RE = re.compile(
    r"(?:每月|每个月|月度|monthly)\s*(?:定投|投入|加仓|dca|invest|contribution)?\s*"
    r"([£$€])?\s*(\d{2,6}(?:\.\d+)?)\s*(英镑|美元|欧元|gbp|usd|eur)?",
    re.IGNORECASE,
)

_HORIZON_RE = re.compile(
    r"(?:长期|持有|投资期限|horizon|hold(?:ing)?\s+for)\s*(\d{1,2})\s*(?:年|years?|yrs?)",
    re.IGNORECASE,
)

_EXPLICIT_REMEMBER_RE = re.compile(
    r"(?:记住|请记住|帮我记住|remember\s+that|remember)\s*[:：,，]?\s*(.{4,180})",
    re.IGNORECASE,
)


def extract_user_memories(user_text: str) -> list[ExtractedMemory]:
    """Deterministically extract high-signal investor constraints & preferences from user input."""
    text = (user_text or "").strip()
    if not text:
        return []

    found: dict[str, ExtractedMemory] = {}

    for pat, label in _ACCOUNT_PATTERNS:
        if pat.search(text):
            found["account_type"] = ExtractedMemory(
                memory_key="account_type",
                category="profile",
                content=f"Investor account wrapper: {label}.",
                confidence=0.95,
            )
            break

    for pat, label in _RISK_PATTERNS:
        if pat.search(text):
            found["risk_tolerance"] = ExtractedMemory(
                memory_key="risk_tolerance",
                category="profile",
                content=f"Investor risk profile: {label}.",
                confidence=0.9,
            )
            break

    dca_match = _DCA_RE.search(text)
    if dca_match:
        sym, amount, unit = dca_match.group(1), dca_match.group(2), dca_match.group(3)
        ccy = "GBP"
        if sym == "$" or (unit and unit.lower() in ("美元", "usd")):
            ccy = "USD"
        elif sym == "€" or (unit and unit.lower() in ("欧元", "eur")):
            ccy = "EUR"
        elif sym == "£" or (unit and unit.lower() in ("英镑", "gbp")):
            ccy = "GBP"
        found["monthly_dca_budget"] = ExtractedMemory(
            memory_key="monthly_dca_budget",
            category="constraint",
            content=f"Monthly DCA investment budget: {amount} {ccy}.",
            confidence=0.95,
        )

    horizon_match = _HORIZON_RE.search(text)
    if horizon_match:
        yrs = horizon_match.group(1)
        found["investment_horizon"] = ExtractedMemory(
            memory_key="investment_horizon",
            category="profile",
            content=f"Target investment horizon: {yrs} years.",
            confidence=0.9,
        )

    for pat, ccy in _CURRENCY_PATTERNS:
        if pat.search(text):
            found["base_currency"] = ExtractedMemory(
                memory_key="base_currency",
                category="profile",
                content=f"Preferred base currency: {ccy}.",
                confidence=0.85,
            )
            break

    explicit_match = _EXPLICIT_REMEMBER_RE.search(text)
    if explicit_match:
        note = explicit_match.group(1).strip().rstrip("。.;；")
        if len(note) >= 4:
            digest = hashlib.sha1(note.lower().encode("utf-8")).hexdigest()[:10]
            found[f"preference_{digest}"] = ExtractedMemory(
                memory_key=f"preference_{digest}",
                category="preference",
                content=note,
                confidence=1.0,
            )

    return list(found.values())


# ── Long-Term Memory Hybrid Recall & Prompt Formatting ────────────────────────


def rank_relevant_memories(
    query: str,
    memories: list[dict[str, Any]],
    *,
    embedder: BaseEmbedder | None = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Recall core investor profile memories plus query-relevant preferences/decisions."""
    if not memories:
        return []

    core = [m for m in memories if m.get("category") in ("profile", "constraint")]
    others = [m for m in memories if m.get("category") not in ("profile", "constraint")]

    if not others:
        return core[:top_k]

    remaining_slots = max(0, top_k - len(core))
    if remaining_slots == 0:
        return core[:top_k]

    q_tokens = set(tokenize_financial(query))
    dense_scores: np.ndarray | None = None
    if embedder is not None:
        try:
            q_vec = embedder.encode([query])[0]
            m_vecs = embedder.encode([str(m.get("content") or "") for m in others])
            dense_scores = m_vecs @ q_vec
        except Exception:
            dense_scores = None

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, mem in enumerate(others):
        m_tokens = set(tokenize_financial(str(mem.get("content") or "")))
        lexical = (len(q_tokens & m_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
        dense = float(dense_scores[idx]) if dense_scores is not None else 0.0
        score = 0.6 * dense + 0.4 * lexical + 0.05 * float(mem.get("confidence") or 1.0)
        scored.append((score, mem))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return core + [m for _, m in scored[:remaining_slots]]


def format_memory_context(memories: list[dict[str, Any]]) -> str:
    """Format recalled long-term memories into a compact prompt block."""
    if not memories:
        return ""
    lines = [
        f"- [{m.get('category', 'memory')}] {m.get('content', '').strip()}"
        for m in memories
        if str(m.get("content") or "").strip()
    ]
    return "\n".join(lines)
