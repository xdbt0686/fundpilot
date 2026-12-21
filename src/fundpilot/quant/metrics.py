"""Vectorized financial risk metrics, technical indicators (RSI/MACD), and correlation matrix."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from fundpilot.data.price_provider import fetch_history_df

logger = logging.getLogger(__name__)
TRADING_DAYS_PER_YEAR = 252


def fetch_close_matrix(
    tickers: list[str],
    period: str = "1y",
    max_workers: int = 8,
) -> pd.DataFrame:
    """Concurrently fetch historical close prices and align them on common trading dates."""
    unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    if not unique:
        return pd.DataFrame()

    series_map: dict[str, pd.Series] = {}
    workers = max(1, min(max_workers, len(unique)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(fetch_history_df, ticker, period, "1d"): ticker for ticker in unique
        }
        for future in as_completed(future_map):
            ticker = future_map[future]
            try:
                _symbol, df = future.result()
                if df is not None and not df.empty and "Close" in df.columns:
                    closes = df["Close"].dropna().copy()
                    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
                    closes = closes[~closes.index.duplicated(keep="last")]
                    if len(closes) >= 10:
                        series_map[ticker] = closes
            except Exception as exc:
                logger.debug("History fetch failed for %s: %s", ticker, exc)

    if not series_map:
        return pd.DataFrame()

    ordered_cols = [t for t in unique if t in series_map]
    frame = pd.DataFrame({t: series_map[t] for t in ordered_cols}).sort_index()
    frame = frame.ffill().dropna(how="any")
    return frame


def compute_log_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns ln(P_t / P_{t-1}) cleanly without inf/NaN."""
    if prices_df.empty or len(prices_df) < 2:
        return pd.DataFrame(columns=prices_df.columns)
    ratios = prices_df / prices_df.shift(1)
    log_ret = np.log(ratios.where(ratios > 0))
    return log_ret.replace([np.inf, -np.inf], np.nan).dropna(how="any")


def _compute_rsi(closes: pd.Series, window: int = 14) -> float | None:
    if len(closes) < window + 1:
        return None
    delta = closes.diff().dropna()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean().iloc[-1]
    avg_loss = losses.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean().iloc[-1]
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(float(100.0 - 100.0 / (1.0 + rs)), 2)


def _compute_macd(closes: pd.Series) -> dict[str, float | None]:
    if len(closes) < 26:
        return {"macd": None, "signal": None, "histogram": None}
    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line
    return {
        "macd": round(float(macd_line.iloc[-1]), 4),
        "signal": round(float(signal_line.iloc[-1]), 4),
        "histogram": round(float(hist.iloc[-1]), 4),
    }


def compute_asset_risk_metrics(
    prices_df: pd.DataFrame,
    *,
    risk_free_rate: float = 0.04,
) -> dict[str, dict[str, Any]]:
    """Compute annualized return, volatility, Sharpe, max drawdown, RSI(14), and MACD."""
    if prices_df.empty or len(prices_df) < 3:
        return {}

    log_ret = compute_log_returns(prices_df)
    metrics: dict[str, dict[str, Any]] = {}

    for col in prices_df.columns:
        closes = prices_df[col].dropna()
        ret = log_ret[col].dropna() if col in log_ret.columns else pd.Series(dtype=float)
        if len(closes) < 3 or len(ret) < 2:
            continue

        mean_daily = float(ret.mean())
        std_daily = float(ret.std(ddof=1))
        ann_return = (np.exp(mean_daily * TRADING_DAYS_PER_YEAR) - 1.0) * 100.0
        ann_vol = std_daily * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        sharpe = (
            ((ann_return / 100.0) - risk_free_rate) / (ann_vol / 100.0)
            if ann_vol > 1e-8
            else 0.0
        )

        running_max = closes.cummax()
        drawdowns = (closes - running_max) / running_max
        max_dd = float(drawdowns.min()) * 100.0
        hist_var95 = float(np.percentile(ret.to_numpy(), 5)) * 100.0

        metrics[str(col)] = {
            "trading_days": len(closes),
            "annual_return_pct": round(float(ann_return), 2),
            "annual_volatility_pct": round(float(ann_vol), 2),
            "sharpe_ratio": round(float(sharpe), 3),
            "max_drawdown_pct": round(float(max_dd), 2),
            "hist_var95_daily_pct": round(float(hist_var95), 2),
            "rsi_14": _compute_rsi(closes, 14),
            "macd": _compute_macd(closes),
        }

    return metrics


def compute_correlation_matrix(prices_df: pd.DataFrame) -> dict[str, Any]:
    """Compute empirical Pearson correlation matrix from aligned daily log returns."""
    log_ret = compute_log_returns(prices_df)
    if log_ret.empty or log_ret.shape[1] < 1:
        return {"tickers": [], "matrix": [], "trading_days": 0}

    corr = log_ret.corr().fillna(0.0)
    tickers = [str(c) for c in corr.columns]
    matrix = [[round(float(val), 4) for val in row] for row in corr.to_numpy()]
    return {
        "tickers": tickers,
        "matrix": matrix,
        "trading_days": len(log_ret),
    }
