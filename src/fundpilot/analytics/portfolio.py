"""Portfolio composition analysis: region exposure, fees, distribution, and warnings."""

from __future__ import annotations

from typing import Any

from fundpilot.analytics.index_taxonomy import get_family_label, get_index_family
from fundpilot.analytics.overlap import analyze_watchlist_overlap
from fundpilot.data.static_provider import get_etf_profile
from fundpilot.schemas import PortfolioReport


def _safe_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def analyze_portfolio(
    tickers: list[str],
    current_poll: dict[str, Any] | None = None,
) -> PortfolioReport:
    """Analyze overall portfolio composition, regional exposure, TER, and concentration risks."""
    unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    poll_data = (current_poll or {}).get("data", {}) or {}

    holdings: dict[str, Any] = {}
    region_exposure: dict[str, list[str]] = {}
    em_tickers: list[str] = []
    ter_values: list[float] = []
    acc_count = 0
    dist_count = 0

    for ticker in unique:
        profile = get_etf_profile(ticker) or {"ticker": ticker}
        price_item = poll_data.get(ticker, {})

        index_tracked = profile.get("index_tracked", "")
        family = get_index_family(index_tracked)
        region_label = get_family_label(family, lang="zh")
        region_exposure.setdefault(region_label, []).append(ticker)

        includes_em = bool(profile.get("includes_emerging_markets"))
        if includes_em or family == "em_only":
            em_tickers.append(ticker)

        policy = (profile.get("distribution_policy") or "").lower()
        if "accum" in policy:
            acc_count += 1
        elif "dist" in policy or "income" in policy:
            dist_count += 1

        ter = _safe_float(profile.get("ter"))
        if ter is not None:
            ter_values.append(ter)

        holdings[ticker] = {
            "name": profile.get("name", ""),
            "index_tracked": index_tracked,
            "region_family": region_label,
            "ter": ter,
            "distribution_policy": profile.get("distribution_policy", ""),
            "includes_em": includes_em,
            "daily_change_pct": _safe_float(price_item.get("daily_change_pct")),
            "latest_price": price_item.get("latest_price"),
        }

    avg_ter = round(sum(ter_values) / len(ter_values), 4) if ter_values else None

    try:
        overlap_summary = analyze_watchlist_overlap(unique).get("summary", "")
    except Exception as exc:
        overlap_summary = f"重叠分析失败：{exc}"

    return {
        "tickers": unique,
        "holdings": holdings,
        "region_exposure": region_exposure,
        "accumulating_count": acc_count,
        "distributing_count": dist_count,
        "em_exposure_tickers": em_tickers,
        "avg_ter": avg_ter,
        "overlap_summary": overlap_summary,
        "concentration_warnings": _build_warnings(region_exposure, em_tickers, unique),
    }


def _build_warnings(
    region_exposure: dict[str, list[str]],
    em_tickers: list[str],
    all_tickers: list[str],
) -> list[str]:
    warnings: list[str] = []
    total = len(all_tickers)
    if total == 0:
        return warnings

    for region, members in region_exposure.items():
        if len(members) >= 2 and len(members) / total >= 0.5:
            warnings.append(
                f"地域集中：{len(members)}/{total} 只 ETF 属于 [{region}]（{', '.join(members)}）"
            )

    if not em_tickers:
        warnings.append("组合中无新兴市场敞口，缺乏地域多样性")

    return warnings
