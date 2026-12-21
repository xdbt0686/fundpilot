"""Shared typed data contracts across FundPilot modules."""

from __future__ import annotations

from typing import Any, TypedDict

# ── Market Data & Polling ─────────────────────────────────────────────────────

class PriceData(TypedDict, total=False):
    ticker: str
    symbol: str
    asset_type: str
    latest_price: float | None
    previous_close: float | None
    day_high: float | None
    day_low: float | None
    daily_change_pct: float | None
    week_change_pct: float | None
    week_change_points: float | None
    month_change_pct: float | None
    ma5: float | None
    ma20: float | None
    vs_ma20_pct: float | None
    volume: int | None
    avg_volume: int | None
    volume_ratio: float | None
    data_date: str
    timestamp: str


class PollResult(TypedDict, total=False):
    polled_at: str
    data: dict[str, PriceData]


class OHLCVBar(TypedDict):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: int


# ── Alerts & Triggers ─────────────────────────────────────────────────────────

class AlertEvent(TypedDict, total=False):
    event_type: str       # daily_move / reversal / stale_data / heartbeat_inspection
    severity: str         # high / medium / low
    ticker: str | None
    title: str
    message: str
    extra: dict[str, Any]


class MarketSummary(TypedDict, total=False):
    polled_at: str | None
    watchlist_size: int
    up_count: int
    down_count: int
    flat_count: int
    max_abs_move_ticker: str | None
    max_abs_move_pct: float


class TriggerResult(TypedDict, total=False):
    should_run_ai: bool
    events: list[AlertEvent]
    inspection_needed: bool
    market_summary: MarketSummary


# ── ETF Profiles ──────────────────────────────────────────────────────────────

class ETFProfile(TypedDict, total=False):
    ticker: str
    name: str
    isin: str
    provider: str
    index_tracked: str
    region_scope: str
    includes_emerging_markets: bool
    ter: float
    distribution_policy: str
    replication_method: str
    fund_domicile: str
    fund_size_gbp_m: float
    core_role: str
    notes: str


# ── Analytics Outputs ─────────────────────────────────────────────────────────

class OverlapPair(TypedDict, total=False):
    ticker_a: str
    ticker_b: str
    overlap_pct: float | None
    overlap_label: str
    reason: str
    note: str
    profiles: dict[str, ETFProfile]


class OverlapReport(TypedDict, total=False):
    pairs: list[OverlapPair]
    high_overlap_pairs: list[OverlapPair]
    summary: str


class CompareResult(TypedDict, total=False):
    ticker_a: str
    ticker_b: str
    profile_a: ETFProfile
    profile_b: ETFProfile
    profile_diff: dict[str, Any]
    price_diff: dict[str, Any]
    summary_points: list[str]


class PortfolioHolding(TypedDict, total=False):
    name: str
    index_tracked: str
    region_family: str
    ter: float | None
    distribution_policy: str
    includes_em: bool
    daily_change_pct: float | None
    latest_price: float | None


class PortfolioReport(TypedDict, total=False):
    tickers: list[str]
    holdings: dict[str, PortfolioHolding]
    region_exposure: dict[str, list[str]]
    accumulating_count: int
    distributing_count: int
    em_exposure_tickers: list[str]
    avg_ter: float | None
    overlap_summary: str
    concentration_warnings: list[str]


# ── Agent Outputs ─────────────────────────────────────────────────────────────

class AgentResult(TypedDict, total=False):
    mode: str
    question: str | None
    summary: MarketSummary | None
    events: list[AlertEvent] | None
    ai_text: str
    data: dict[str, Any] | None
