"""ETF holdings overlap estimation based on shared index taxonomy."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from fundpilot.analytics.index_taxonomy import get_index_family, lookup_family_overlap
from fundpilot.data.static_provider import get_etf_profile
from fundpilot.schemas import OverlapPair, OverlapReport

_OVERLAP_UNKNOWN = "unknown"


def _overlap_label(pct: float) -> str:
    if pct >= 0.90:
        return "极高"
    if pct >= 0.60:
        return "高"
    if pct >= 0.30:
        return "中"
    if pct >= 0.10:
        return "低"
    return "极低"


def _build_reason(profile_a: dict[str, Any], profile_b: dict[str, Any], overlap: float) -> str:
    idx_a = profile_a.get("index_tracked", "")
    idx_b = profile_b.get("index_tracked", "")
    ticker_a = profile_a.get("ticker", "A")
    ticker_b = profile_b.get("ticker", "B")

    if idx_a and idx_a == idx_b:
        return f"两者均跟踪 {idx_a}，指数完全相同"

    fa = get_index_family(idx_a)
    fb = get_index_family(idx_b)
    if fa and fa == fb:
        return f"跟踪同一指数族（{fa}）：{idx_a} vs {idx_b}"
    if overlap >= 0.60:
        return f"{ticker_a}（{idx_a}）覆盖范围包含大部分 {ticker_b}（{idx_b}）成分股"
    if overlap <= 0.05:
        return f"{ticker_a}（{idx_a}）与 {ticker_b}（{idx_b}）地域/风格几乎不重合"
    return f"{ticker_a}（{idx_a}）与 {ticker_b}（{idx_b}）存在部分区域交叉"


def _build_note(overlap: float, profile_a: dict[str, Any], profile_b: dict[str, Any]) -> str:
    ticker_a = profile_a.get("ticker", "A")
    ticker_b = profile_b.get("ticker", "B")

    if overlap >= 0.90:
        return f"持仓高度重复，{ticker_a} 与 {ticker_b} 同时持有意义不大，建议二选一"
    if overlap >= 0.60:
        return "存在较大重叠，需确认是否有意增加该区域敞口"
    if overlap >= 0.30:
        return "部分重叠，分散效果有限，留意总敞口占比"
    if overlap <= 0.05:
        return "互补性强，组合持有可有效分散地域/风格风险"
    return "重叠度适中，可结合目标配置权重评估是否值得同时持有"


def compare_overlap(ticker_a: str, ticker_b: str) -> OverlapPair:
    """Estimate holdings overlap between two ETFs."""
    ta = ticker_a.upper().strip()
    tb = ticker_b.upper().strip()

    profile_a = get_etf_profile(ta) or {"ticker": ta}
    profile_b = get_etf_profile(tb) or {"ticker": tb}

    idx_a = profile_a.get("index_tracked", "")
    idx_b = profile_b.get("index_tracked", "")
    overlap = lookup_family_overlap(get_index_family(idx_a), get_index_family(idx_b))

    if overlap is None:
        return {
            "ticker_a": ta,
            "ticker_b": tb,
            "overlap_pct": None,
            "overlap_label": _OVERLAP_UNKNOWN,
            "reason": f"无法识别指数族：{idx_a!r} / {idx_b!r}",
            "note": "请手动核查两只 ETF 的指数构成",
            "profiles": {ta: profile_a, tb: profile_b},
        }

    return {
        "ticker_a": ta,
        "ticker_b": tb,
        "overlap_pct": round(overlap, 4),
        "overlap_label": _overlap_label(overlap),
        "reason": _build_reason(profile_a, profile_b, overlap),
        "note": _build_note(overlap, profile_a, profile_b),
        "profiles": {ta: profile_a, tb: profile_b},
    }


def analyze_watchlist_overlap(tickers: list[str]) -> OverlapReport:
    """Run pairwise overlap analysis across all unique ETFs in the watchlist."""
    unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    pairs: list[OverlapPair] = []
    high_overlap: list[OverlapPair] = []

    for a, b in combinations(unique, 2):
        result = compare_overlap(a, b)
        pairs.append(result)

        pct = result.get("overlap_pct")
        if pct is not None and pct >= 0.60:
            high_overlap.append(
                {
                    "ticker_a": a,
                    "ticker_b": b,
                    "overlap_pct": pct,
                    "overlap_label": result["overlap_label"],
                    "reason": result.get("reason", ""),
                }
            )

    high_overlap.sort(key=lambda x: x.get("overlap_pct") or 0.0, reverse=True)

    if not high_overlap:
        summary = f"watchlist 共 {len(unique)} 只 ETF，两两重叠度均低于 60%，整体分散性良好。"
    else:
        top = high_overlap[0]
        summary = (
            f"watchlist 共 {len(unique)} 只 ETF，发现 {len(high_overlap)} 对高重叠组合。"
            f"重叠最高：{top['ticker_a']} vs {top['ticker_b']}（"
            f"{(top['overlap_pct'] or 0) * 100:.0f}%，{top['overlap_label']}）。"
        )

    return {
        "pairs": pairs,
        "high_overlap_pairs": high_overlap,
        "summary": summary,
    }
