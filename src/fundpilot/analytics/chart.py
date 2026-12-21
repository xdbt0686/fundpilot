"""Candlestick chart rendering (mplfinance) and historical trend summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from fundpilot.config import CHARTS_DIR
from fundpilot.data.price_provider import VALID_PERIODS, fetch_history_df

_PERIOD_LABELS: dict[str, str] = {
    "1mo": "1 Month",
    "3mo": "3 Months",
    "6mo": "6 Months",
    "1y": "1 Year",
    "2y": "2 Years",
    "5y": "5 Years",
}


def plot_kline(
    ticker: str,
    period: str = "3mo",
    show: bool = True,
    save: bool = False,
) -> Path | None:
    """Render a candlestick chart with MA5/MA20 overlays using mplfinance."""
    try:
        import mplfinance as mpf
    except ImportError as exc:
        raise RuntimeError(
            "mplfinance is required for static chart generation. "
            "Install optional dependency: pip install 'fundpilot[chart]'"
        ) from exc

    normalized = ticker.upper().strip()
    safe_period = period if period in VALID_PERIODS else "3mo"

    symbol, hist = fetch_history_df(normalized, period=safe_period, interval="1d")
    if not symbol:
        raise ValueError(f"无法解析 ticker：{normalized}")
    if hist is None or hist.empty:
        raise ValueError(f"未能获取 {normalized} 的历史数据（symbol={symbol}）")

    df = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[df["Volume"] >= 0]

    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        marketcolors=mpf.make_marketcolors(
            up="#26a69a",
            down="#ef5350",
            edge="inherit",
            wick="inherit",
            volume={"up": "#26a69a", "down": "#ef5350"},
        ),
        gridstyle="--",
        gridcolor="#2a2a2a",
        facecolor="#1a1a2e",
        figcolor="#1a1a2e",
        rc={"font.size": 9},
    )

    ma5 = df["Close"].rolling(5).mean()
    ma20 = df["Close"].rolling(20).mean()
    addplots = [
        mpf.make_addplot(ma5, color="#f5a623", width=1.2, label="MA5"),
        mpf.make_addplot(ma20, color="#7b61ff", width=1.2, label="MA20"),
    ]

    kwargs: dict[str, Any] = {
        "type": "candle",
        "style": style,
        "addplot": addplots,
        "volume": True,
        "title": f"{normalized}  {_PERIOD_LABELS.get(safe_period, safe_period)} Candlestick",
        "figsize": (14, 8),
        "tight_layout": True,
        "warn_too_much_data": len(df) + 1,
    }

    save_path: Path | None = None
    if save:
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = CHARTS_DIR / f"{normalized}_{safe_period}.png"
        kwargs["savefig"] = {"fname": str(save_path), "dpi": 150, "bbox_inches": "tight"}

    if show or save:
        mpf.plot(df, **kwargs)

    return save_path


def get_history_summary(ticker: str, period: str = "3mo") -> dict[str, Any]:
    """Return structured OHLCV trend metrics for LLM consumption without plotting."""
    normalized = ticker.upper().strip()
    safe_period = period if period in VALID_PERIODS else "3mo"

    symbol, hist = fetch_history_df(normalized, period=safe_period, interval="1d")
    if not symbol:
        return {"error": f"无法解析 ticker：{normalized}"}
    if hist is None or hist.empty:
        return {"error": f"未能获取 {normalized} 历史数据"}

    closes = hist["Close"].dropna()
    if closes.empty:
        return {"error": f"{normalized} 收盘价数据为空"}

    volumes = hist["Volume"].dropna() if "Volume" in hist else pd.Series(dtype=float)

    start_price = round(float(closes.iloc[0]), 4)
    end_price = round(float(closes.iloc[-1]), 4)
    total_pct = round((end_price - start_price) / start_price * 100, 2) if start_price else None

    period_high = round(float(closes.max()), 4)
    period_low = round(float(closes.min()), 4)
    drawdown = round((end_price - period_high) / period_high * 100, 2) if period_high else None

    ma5_latest = round(float(closes.tail(5).mean()), 4) if len(closes) >= 5 else None
    ma20_latest = round(float(closes.tail(20).mean()), 4) if len(closes) >= 20 else None
    above_ma20 = (end_price > ma20_latest) if ma20_latest is not None else None
    avg_vol = int(volumes.mean()) if len(volumes) >= 2 else None

    weekly = (
        closes.resample("W")
        .last()
        .pct_change()
        .dropna()
        .tail(8)
        .mul(100)
        .round(2)
        .tolist()
    )

    return {
        "ticker": normalized,
        "period": safe_period,
        "symbol": symbol,
        "start_date": str(closes.index[0].date()),
        "end_date": str(closes.index[-1].date()),
        "trading_days": len(closes),
        "start_price": start_price,
        "end_price": end_price,
        "total_change_pct": total_pct,
        "period_high": period_high,
        "period_low": period_low,
        "drawdown_from_high_pct": drawdown,
        "avg_daily_volume": avg_vol,
        "ma5_latest": ma5_latest,
        "ma20_latest": ma20_latest,
        "above_ma20": above_ma20,
        "weekly_returns": weekly,
    }
