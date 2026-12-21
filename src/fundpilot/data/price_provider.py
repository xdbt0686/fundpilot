"""Unified Yahoo Finance data provider with symbol resolution and concurrent fetching."""

from __future__ import annotations

import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import yfinance as yf

from fundpilot.config import utc_now_iso
from fundpilot.schemas import OHLCVBar, PriceData

logger = logging.getLogger(__name__)

VALID_PERIODS = frozenset({"1mo", "3mo", "6mo", "1y", "2y", "5y"})

# Known ticker overrides (avoids unnecessary 404 probing for LSE-listed UCITS ETFs)
SYMBOL_OVERRIDES: dict[str, str] = {
    "VUAG": "VUAG.L",
    "CSP1": "CSP1.L",
    "SWDA": "SWDA.L",
    "HMWS": "HMWO.L",  # Yahoo Finance uses HMWO.L for HSBC MSCI World
    "VWRP": "VWRP.L",
    "VWRL": "VWRL.L",
    "EQQQ": "EQQQ.L",
    "XNAQ": "XNAQ.L",
    "IUSA": "IUSA.L",
    "XDWD": "XDWD.L",
    "IEEM": "IEEM.L",
}

_PROBE_SUFFIXES: tuple[str, ...] = ("", ".L", ".AS", ".DE", ".PA", ".MI")

_SYMBOL_CACHE: dict[str, str | None] = {}
_CACHE_LOCK = threading.Lock()


def resolve_symbol(ticker: str) -> str | None:
    """Map a user-facing ticker to a yfinance-compatible symbol with thread-safe caching."""
    normalized = ticker.upper().strip()
    if not normalized:
        return None

    with _CACHE_LOCK:
        if normalized in _SYMBOL_CACHE:
            return _SYMBOL_CACHE[normalized]

    # Direct overrides, indices, crypto pairs, or already exchange-qualified symbols
    resolved: str | None = None
    if normalized in SYMBOL_OVERRIDES:
        resolved = SYMBOL_OVERRIDES[normalized]
    elif normalized.startswith("^") or "-" in normalized or "." in normalized:
        resolved = normalized
    else:
        for suffix in _PROBE_SUFFIXES:
            candidate = normalized + suffix
            try:
                hist = yf.Ticker(candidate).history(period="5d", interval="1d")
                if hist is not None and not hist.empty:
                    resolved = candidate
                    break
            except Exception as exc:
                logger.debug("Symbol probe failed for %s: %s", candidate, exc)
                continue

    with _CACHE_LOCK:
        _SYMBOL_CACHE[normalized] = resolved
    return resolved


def clear_symbol_cache() -> None:
    with _CACHE_LOCK:
        _SYMBOL_CACHE.clear()


def _safe_round(value: Any, decimals: int = 4) -> float | None:
    try:
        if value is None:
            return None
        num = float(value)
        return None if math.isnan(num) else round(num, decimals)
    except (TypeError, ValueError):
        return None


def _classify_asset(ticker: str, symbol: str) -> str:
    if ticker.startswith("^"):
        return "index"
    if any(tag in ticker for tag in ("-USD", "-GBP", "-EUR")):
        return "crypto"
    if symbol.endswith(".L"):
        return "uk_asset"
    if "." in symbol:
        return "intl_asset"
    return "us_asset"


def fetch_history_df(
    ticker: str,
    period: str = "3mo",
    interval: str = "1d",
) -> tuple[str | None, pd.DataFrame | None]:
    """Fetch raw OHLCV history DataFrame using resolved Yahoo Finance symbol."""
    normalized = ticker.upper().strip()
    safe_period = period if period in VALID_PERIODS else "3mo"
    symbol = resolve_symbol(normalized)
    if not symbol:
        return None, None

    try:
        hist = yf.Ticker(symbol).history(period=safe_period, interval=interval)
    except Exception as exc:
        logger.warning("Failed to fetch history for %s (%s): %s", normalized, symbol, exc)
        return symbol, None

    if hist is None or hist.empty:
        return symbol, None

    return symbol, hist


def fetch_ohlcv_bars(ticker: str, period: str = "3mo") -> tuple[str | None, list[OHLCVBar]]:
    """Return clean OHLCV bars formatted for TradingView Lightweight Charts."""
    symbol, hist = fetch_history_df(ticker, period=period, interval="1d")
    if hist is None or hist.empty:
        return symbol, []

    df = hist.copy()
    price_cols = ["Open", "High", "Low", "Close"]
    df[price_cols] = df[price_cols].ffill().bfill()
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].fillna(0)
    else:
        df["Volume"] = 0

    bars: list[OHLCVBar] = []
    for dt, row in df.iterrows():
        try:
            bars.append(
                {
                    "time": dt.strftime("%Y-%m-%d"),
                    "open": round(float(row["Open"]), 4),
                    "high": round(float(row["High"]), 4),
                    "low": round(float(row["Low"]), 4),
                    "close": round(float(row["Close"]), 4),
                    "volume": max(0, int(row["Volume"])),
                }
            )
        except Exception as exc:
            logger.debug("Skipping malformed OHLCV bar for %s: %s", ticker, exc)
            continue
    return symbol, bars


def get_latest_price(ticker: str) -> PriceData | None:
    """Fetch latest daily bar and momentum indicators for a single ticker."""
    normalized = ticker.upper().strip()
    symbol, hist = fetch_history_df(normalized, period="1mo", interval="1d")
    if not symbol or hist is None or hist.empty:
        return None

    closes = hist["Close"].dropna()
    if len(closes) < 1:
        return None

    latest_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else None
    last_date = closes.index[-1]

    def _bar_val(col: str) -> float | None:
        if col not in hist.columns:
            return None
        val = hist.at[last_date, col]
        try:
            num = float(val)
            return None if math.isnan(num) else num
        except (TypeError, ValueError):
            return None

    day_high = _safe_round(_bar_val("High"))
    day_low = _safe_round(_bar_val("Low"))
    raw_vol = _bar_val("Volume")
    latest_volume = int(raw_vol) if raw_vol is not None else None

    daily_change_pct = None
    if prev_close and prev_close != 0:
        daily_change_pct = round((latest_close - prev_close) / prev_close * 100, 2)

    week_change_pct = None
    week_change_points = None
    if len(closes) >= 6:
        week_ago = float(closes.iloc[-6])
        if week_ago != 0:
            week_change_pct = round((latest_close - week_ago) / week_ago * 100, 2)
            week_change_points = round(latest_close - week_ago, 4)

    month_change_pct = None
    if len(closes) >= 2:
        first_close = float(closes.iloc[0])
        if first_close != 0:
            month_change_pct = round((latest_close - first_close) / first_close * 100, 2)

    ma5 = _safe_round(closes.tail(5).mean()) if len(closes) >= 5 else None
    ma20 = _safe_round(closes.tail(20).mean()) if len(closes) >= 20 else None
    vs_ma20_pct = round((latest_close - ma20) / ma20 * 100, 2) if ma20 and ma20 != 0 else None

    avg_volume = None
    if "Volume" in hist.columns:
        aligned_vol = hist["Volume"].reindex(closes.index).dropna()
        if len(aligned_vol) >= 2:
            avg_volume = int(aligned_vol.tail(20).mean())
    volume_ratio = (
        round(latest_volume / avg_volume, 2)
        if latest_volume and avg_volume and avg_volume > 0
        else None
    )

    return {
        "ticker": normalized,
        "symbol": symbol,
        "asset_type": _classify_asset(normalized, symbol),
        "latest_price": _safe_round(latest_close),
        "previous_close": _safe_round(prev_close),
        "day_high": day_high,
        "day_low": day_low,
        "daily_change_pct": daily_change_pct,
        "week_change_pct": week_change_pct,
        "week_change_points": week_change_points,
        "month_change_pct": month_change_pct,
        "ma5": ma5,
        "ma20": ma20,
        "vs_ma20_pct": vs_ma20_pct,
        "volume": latest_volume,
        "avg_volume": avg_volume,
        "volume_ratio": volume_ratio,
        "data_date": str(last_date.date()),
        "timestamp": utc_now_iso(),
    }


def fetch_prices_batch(
    tickers: list[str],
    max_workers: int = 8,
) -> dict[str, PriceData]:
    """Concurrently fetch latest prices for all tickers while preserving watchlist order."""
    unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    if not unique:
        return {}

    workers = max(1, min(max_workers, len(unique)))
    fetched: dict[str, PriceData] = {}

    if workers == 1:
        for ticker in unique:
            item = get_latest_price(ticker)
            if item:
                fetched[ticker] = item
        return fetched

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(get_latest_price, ticker): ticker for ticker in unique}
        for future in as_completed(future_map):
            ticker = future_map[future]
            try:
                item = future.result()
                if item:
                    fetched[ticker] = item
            except Exception as exc:
                logger.warning("Price fetch failed for %s: %s", ticker, exc)

    # Preserve input order for deterministic display
    return {t: fetched[t] for t in unique if t in fetched}
