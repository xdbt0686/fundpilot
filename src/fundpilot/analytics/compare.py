"""Side-by-side ETF comparison covering static profiles and daily price divergence."""

from __future__ import annotations

from typing import Any

from fundpilot.data.static_provider import get_etf_profile
from fundpilot.schemas import CompareResult


def _safe_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def compare_etfs(
    ticker_a: str,
    ticker_b: str,
    current_poll: dict[str, Any] | None = None,
) -> CompareResult:
    """Compare two ETFs across profile attributes and latest price movement."""
    ta = ticker_a.upper().strip()
    tb = ticker_b.upper().strip()

    profile_a = get_etf_profile(ta) or {"ticker": ta}
    profile_b = get_etf_profile(tb) or {"ticker": tb}

    profile_diff = _diff_profiles(ta, profile_a, tb, profile_b)
    price_diff = _diff_prices(ta, tb, current_poll)
    summary = _build_summary(profile_diff, price_diff, ta, tb)

    return {
        "ticker_a": ta,
        "ticker_b": tb,
        "profile_a": profile_a,
        "profile_b": profile_b,
        "profile_diff": profile_diff,
        "price_diff": price_diff,
        "summary_points": summary,
    }


def _diff_profiles(
    ta: str,
    pa: dict[str, Any],
    tb: str,
    pb: dict[str, Any],
) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    fields = (
        "index_tracked",
        "region_scope",
        "includes_emerging_markets",
        "ter",
        "distribution_policy",
        "replication_method",
        "fund_domicile",
        "fund_size_gbp_m",
        "core_role",
        "provider",
    )

    for field in fields:
        va = pa.get(field)
        vb = pb.get(field)
        if va != vb:
            diff[field] = {ta: va, tb: vb}

    ter_a = _safe_float(pa.get("ter"))
    ter_b = _safe_float(pb.get("ter"))
    if ter_a is not None and ter_b is not None:
        diff["ter_gap"] = round(ter_b - ter_a, 4)

    size_a = _safe_float(pa.get("fund_size_gbp_m"))
    size_b = _safe_float(pb.get("fund_size_gbp_m"))
    if size_a and size_b:
        diff["size_ratio"] = round(size_b / size_a, 2)

    return diff


def _diff_prices(
    ta: str,
    tb: str,
    current_poll: dict[str, Any] | None,
) -> dict[str, Any]:
    if not current_poll:
        return {}

    data = current_poll.get("data", {}) or {}
    item_a = data.get(ta, {})
    item_b = data.get(tb, {})
    if not item_a and not item_b:
        return {}

    pct_a = _safe_float(item_a.get("daily_change_pct"))
    pct_b = _safe_float(item_b.get("daily_change_pct"))

    result: dict[str, Any] = {
        ta: {"latest_price": item_a.get("latest_price"), "daily_change_pct": pct_a},
        tb: {"latest_price": item_b.get("latest_price"), "daily_change_pct": pct_b},
    }

    if pct_a is not None and pct_b is not None:
        spread = round(pct_a - pct_b, 4)
        result["spread_pct"] = spread
        if abs(spread) > 0.3:
            result["spread_note"] = f"{ta} 今日比 {tb} 多 {spread:+.2f}%，存在明显价格分化"

    return result


def _build_summary(
    profile_diff: dict[str, Any],
    price_diff: dict[str, Any],
    ta: str,
    tb: str,
) -> list[str]:
    points: list[str] = []

    if "index_tracked" in profile_diff:
        v = profile_diff["index_tracked"]
        points.append(f"指数不同：{ta} 跟踪 {v.get(ta)}，{tb} 跟踪 {v.get(tb)}")
    else:
        points.append(f"{ta} 与 {tb} 跟踪相同指数")

    if "ter" in profile_diff:
        v = profile_diff["ter"]
        gap = profile_diff.get("ter_gap", 0)
        suffix = f"（差距 {gap:+.4f}%）" if gap else ""
        points.append(f"费率：{ta} TER={v.get(ta)}%，{tb} TER={v.get(tb)}%{suffix}")

    if "distribution_policy" in profile_diff:
        v = profile_diff["distribution_policy"]
        points.append(f"分红政策：{ta}={v.get(ta)}，{tb}={v.get(tb)}")

    if "includes_emerging_markets" in profile_diff:
        v = profile_diff["includes_emerging_markets"]
        points.append(
            f"新兴市场敞口：{ta}={'含 EM' if v.get(ta) else '不含 EM'}，"
            f"{tb}={'含 EM' if v.get(tb) else '不含 EM'}"
        )

    if "size_ratio" in profile_diff:
        points.append(f"规模倍数：{tb} 规模是 {ta} 的 {profile_diff['size_ratio']}x")

    if price_diff.get("spread_note"):
        points.append(price_diff["spread_note"])

    return points
