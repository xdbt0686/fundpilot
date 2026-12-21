"""Historical portfolio backtest engine & incremental buy-only rebalance planner."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from fundpilot.quant.metrics import TRADING_DAYS_PER_YEAR


def _normalize_weights(n: int, weights: Sequence[float] | None) -> np.ndarray:
    if weights is None or len(weights) != n:
        return np.full(n, 1.0 / n, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    total = float(w.sum())
    if total <= 0.0:
        return np.full(n, 1.0 / n, dtype=np.float64)
    return w / total


def run_historical_backtest(
    prices_df: pd.DataFrame,
    *,
    weights: Sequence[float] | None = None,
    benchmark_series: pd.Series | None = None,
    initial_capital: float = 10_000.0,
    monthly_dca: float = 0.0,
    rebalance_freq: Literal["none", "monthly", "quarterly"] = "quarterly",
    risk_free_rate: float = 0.04,
) -> dict[str, Any]:
    """Run a realistic vectorized historical portfolio backtest with optional DCA & rebalancing."""
    clean = prices_df.dropna(how="any").sort_index()
    if clean.empty or len(clean) < 10:
        raise ValueError("Need at least 10 aligned trading days for historical backtest.")

    tickers = [str(c) for c in clean.columns]
    n_assets = len(tickers)
    w_target = _normalize_weights(n_assets, weights)
    dates = clean.index
    px = clean.to_numpy(dtype=np.float64)

    # Simulate shares day-by-day to support periodic rebalancing + monthly DCA accurately
    shares = (initial_capital * w_target) / px[0]
    total_contributed = float(initial_capital)
    equity_curve = np.zeros(len(clean), dtype=np.float64)
    contrib_curve = np.zeros(len(clean), dtype=np.float64)
    daily_twr = np.zeros(len(clean), dtype=np.float64)

    equity_curve[0] = initial_capital
    contrib_curve[0] = initial_capital
    prev_month = (dates[0].year, dates[0].month)
    prev_quarter = (dates[0].year, (dates[0].month - 1) // 3)

    for t in range(1, len(clean)):
        val_before_flow = float(np.dot(shares, px[t]))
        daily_twr[t] = (val_before_flow / max(equity_curve[t - 1], 1e-12)) - 1.0

        cur_month = (dates[t].year, dates[t].month)
        cur_quarter = (dates[t].year, (dates[t].month - 1) // 3)

        # Monthly DCA inflow on first trading day of a new month
        if monthly_dca > 0.0 and cur_month != prev_month:
            shares += (monthly_dca * w_target) / px[t]
            total_contributed += monthly_dca
            val_before_flow += monthly_dca

        # Periodic rebalancing
        should_rebalance = (
            (rebalance_freq == "monthly" and cur_month != prev_month)
            or (rebalance_freq == "quarterly" and cur_quarter != prev_quarter)
        )
        if should_rebalance and val_before_flow > 0.0:
            shares = (val_before_flow * w_target) / px[t]

        equity_curve[t] = float(np.dot(shares, px[t]))
        contrib_curve[t] = total_contributed
        prev_month = cur_month
        prev_quarter = cur_quarter

    # Time-weighted cumulative index (isolates strategy performance from DCA inflows)
    twr_index = np.cumprod(1.0 + daily_twr)
    total_twr_return = float(twr_index[-1] - 1.0)
    n_days = len(clean)
    years = max(n_days / TRADING_DAYS_PER_YEAR, 1.0 / TRADING_DAYS_PER_YEAR)
    cagr = float((twr_index[-1] ** (1.0 / years)) - 1.0)

    r_series = daily_twr[1:]
    ann_vol = float(np.std(r_series, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(r_series) > 1 else 0.0
    sharpe = (cagr - risk_free_rate) / ann_vol if ann_vol > 1e-9 else 0.0

    downside = r_series[r_series < 0.0]
    downside_vol = (
        float(np.std(downside, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside) > 1 else 0.0
    )
    sortino = (cagr - risk_free_rate) / downside_vol if downside_vol > 1e-9 else 0.0

    running_peak = np.maximum.accumulate(twr_index)
    dd_series = (twr_index - running_peak) / np.clip(running_peak, 1e-12, None)
    trough_idx = int(np.argmin(dd_series))
    peak_idx = int(np.argmax(twr_index[: trough_idx + 1])) if trough_idx > 0 else 0
    max_dd = float(dd_series[trough_idx])

    # Downsample curve for compact API / LLM payload (up to 60 points)
    step_stride = max(1, len(clean) // 60)
    sampled_indices = list(range(0, len(clean), step_stride))
    if sampled_indices[-1] != len(clean) - 1:
        sampled_indices.append(len(clean) - 1)

    curve = [
        {
            "date": str(dates[i].date()),
            "equity": round(float(equity_curve[i]), 2),
            "contributed": round(float(contrib_curve[i]), 2),
            "twr_return_pct": round(float((twr_index[i] - 1.0) * 100.0), 2),
            "drawdown_pct": round(float(dd_series[i] * 100.0), 2),
        }
        for i in sampled_indices
    ]

    result: dict[str, Any] = {
        "tickers": tickers,
        "weights": {t: round(float(w), 4) for t, w in zip(tickers, w_target, strict=True)},
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "trading_days": n_days,
        "rebalance_freq": rebalance_freq,
        "initial_capital": round(float(initial_capital), 2),
        "monthly_dca": round(float(monthly_dca), 2),
        "total_contributed": round(total_contributed, 2),
        "ending_equity": round(float(equity_curve[-1]), 2),
        "net_profit": round(float(equity_curve[-1] - total_contributed), 2),
        "total_return_pct": round(total_twr_return * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "annual_volatility_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "max_drawdown_window": {
            "peak_date": str(dates[peak_idx].date()),
            "trough_date": str(dates[trough_idx].date()),
        },
        "equity_curve": curve,
    }

    if benchmark_series is not None and not benchmark_series.empty:
        aligned_bm = benchmark_series.reindex(dates).ffill().bfill().to_numpy(dtype=np.float64)
        if len(aligned_bm) == len(clean) and aligned_bm[0] > 0:
            bm_index = aligned_bm / aligned_bm[0]
            bm_total_ret = float(bm_index[-1] - 1.0)
            bm_cagr = float((bm_index[-1] ** (1.0 / years)) - 1.0)
            bm_ret = np.diff(bm_index) / np.clip(bm_index[:-1], 1e-12, None)
            active_ret = r_series - bm_ret
            tracking_err = (
                float(np.std(active_ret, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
                if len(active_ret) > 1
                else 0.0
            )
            result["benchmark"] = {
                "name": str(benchmark_series.name or "Benchmark"),
                "total_return_pct": round(bm_total_ret * 100.0, 2),
                "cagr_pct": round(bm_cagr * 100.0, 2),
                "excess_return_pct": round((total_twr_return - bm_total_ret) * 100.0, 2),
                "excess_cagr_pct": round((cagr - bm_cagr) * 100.0, 2),
                "tracking_error_pct": round(tracking_err * 100.0, 2),
            }

    return result


def compute_risk_parity_weights(cov_daily: np.ndarray) -> np.ndarray:
    """Compute exact long-only Equal Risk Contribution (Risk Parity) weights via Spinu/Roncalli CCD.

    Solves the strictly convex problem min_{x>0} 0.5 * x^T Sigma x - (1/n) * sum(ln x_i)
    via cyclical coordinate descent, guaranteeing global convergence even with negatively
    correlated hedging assets (e.g., government bonds vs equities).
    """
    n = cov_daily.shape[0]
    cov = np.asarray(cov_daily, dtype=np.float64) * TRADING_DAYS_PER_YEAR
    cov = 0.5 * (cov + cov.T)
    diag = np.clip(np.diag(cov), 1e-10, None)
    x = 1.0 / np.sqrt(diag)
    budget = 1.0 / n

    for _ in range(100):
        x_prev = x.copy()
        for i in range(n):
            a = float(diag[i])
            b = float(np.dot(cov[i], x) - a * x[i])
            disc = b * b + 4.0 * a * budget
            x[i] = max((-b + math.sqrt(disc)) / (2.0 * a), 1e-10)
        if float(np.max(np.abs(x - x_prev))) < 1e-10:
            break

    w = x / float(x.sum())
    return w


def compute_incremental_rebalance_plan(
    tickers: list[str],
    current_values: Sequence[float],
    *,
    new_cash: float = 500.0,
    strategy: Literal["equal", "risk_parity", "target_weights"] = "risk_parity",
    target_weights: Sequence[float] | None = None,
    cov_daily: np.ndarray | None = None,
    currency: str = "GBP",
) -> dict[str, Any]:
    """Allocate incremental cash (buy-only, zero-sell tax-efficient) to minimize portfolio weight drift."""
    n = len(tickers)
    if n == 0:
        raise ValueError("tickers must not be empty")
    if new_cash <= 0:
        raise ValueError("new_cash must be positive")

    cur_val = np.clip(np.asarray(current_values, dtype=np.float64).reshape(n), 0.0, None)
    cur_total = float(cur_val.sum())
    cur_w = cur_val / cur_total if cur_total > 0 else np.zeros(n, dtype=np.float64)

    if strategy == "target_weights" and target_weights is not None and len(target_weights) == n:
        tgt_w = _normalize_weights(n, target_weights)
    elif strategy == "risk_parity" and cov_daily is not None and cov_daily.shape == (n, n):
        tgt_w = compute_risk_parity_weights(cov_daily)
    else:
        tgt_w = np.full(n, 1.0 / n, dtype=np.float64)

    post_total = cur_total + float(new_cash)
    ideal_post_val = post_total * tgt_w
    # Buy-only deficits: only top up underweight assets without triggering taxable sells
    deficits = np.maximum(ideal_post_val - cur_val, 0.0)
    deficit_sum = float(deficits.sum())
    if deficit_sum > 1e-9:
        buy_amounts = float(new_cash) * (deficits / deficit_sum)
    else:
        buy_amounts = float(new_cash) * tgt_w

    post_val = cur_val + buy_amounts
    post_w = post_val / max(float(post_val.sum()), 1e-12)

    drift_before = float(np.sum(np.abs(cur_w - tgt_w)) * 50.0) if cur_total > 0 else 100.0
    drift_after = float(np.sum(np.abs(post_w - tgt_w)) * 50.0)

    orders: list[dict[str, Any]] = []
    for i, tk in enumerate(tickers):
        orders.append(
            {
                "ticker": tk,
                "current_value": round(float(cur_val[i]), 2),
                "current_weight_pct": round(float(cur_w[i] * 100.0), 2),
                "target_weight_pct": round(float(tgt_w[i] * 100.0), 2),
                "buy_amount": round(float(buy_amounts[i]), 2),
                "post_trade_value": round(float(post_val[i]), 2),
                "post_trade_weight_pct": round(float(post_w[i] * 100.0), 2),
                "drift_before_pp": round(float((cur_w[i] - tgt_w[i]) * 100.0), 2),
                "drift_after_pp": round(float((post_w[i] - tgt_w[i]) * 100.0), 2),
            }
        )

    orders.sort(key=lambda r: r["buy_amount"], reverse=True)
    return {
        "strategy": strategy,
        "currency": currency,
        "current_total_value": round(cur_total, 2),
        "new_cash": round(float(new_cash), 2),
        "post_total_value": round(post_total, 2),
        "total_drift_before_pp": round(drift_before, 2),
        "total_drift_after_pp": round(drift_after, 2),
        "drift_reduction_pp": round(drift_before - drift_after, 2),
        "buy_only": True,
        "orders": orders,
    }
