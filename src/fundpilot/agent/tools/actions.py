"""Quant research (backtest/rebalance) and HITL approval-gated action tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from fundpilot.agent.tools.registry import ToolContext, ToolPermission, ToolSpec
from fundpilot.config import MONITOR_SETTINGS_FILE, load_settings, save_json
from fundpilot.quant.backtest import (
    compute_incremental_rebalance_plan,
    run_historical_backtest,
)
from fundpilot.quant.metrics import compute_log_returns, fetch_close_matrix
from fundpilot.quant.risk_models import shrink_covariance

# ── Read-Only Quant Tool Schemas ──────────────────────────────────────────────


class BacktestArgs(BaseModel):
    tickers: list[str] | None = Field(
        default=None,
        description="Portfolio tickers to backtest (e.g. ['VUAG', 'XNAQ']). Defaults to watchlist.",
    )
    weights: list[float] | None = Field(
        default=None,
        description="Optional weights matching tickers (auto-normalized). Equal-weight if omitted.",
    )
    period: Literal["6mo", "1y", "2y", "3y", "5y"] = Field(
        default="2y",
        description="Historical backtest lookback period.",
    )
    initial_capital: float = Field(default=10_000.0, gt=0.0, le=10_000_000.0)
    monthly_dca: float = Field(default=0.0, ge=0.0, le=500_000.0)
    rebalance_freq: Literal["none", "monthly", "quarterly"] = Field(default="quarterly")
    benchmark: str | None = Field(
        default="VUAG",
        description="Optional benchmark ticker for excess return & tracking error comparison.",
    )


class PlanRebalanceArgs(BaseModel):
    tickers: list[str] | None = Field(
        default=None,
        description="Tickers to allocate new cash across. Defaults to synced broker holdings or watchlist.",
    )
    current_values: list[float] | None = Field(
        default=None,
        description="Current market value per ticker (optional if broker holdings are synced).",
    )
    new_cash: float = Field(
        default=500.0,
        gt=0.0,
        le=1_000_000.0,
        description="New incremental cash to deploy (buy-only, zero selling).",
    )
    strategy: Literal["equal", "risk_parity", "target_weights"] = Field(
        default="risk_parity",
        description="Target allocation rule: 'risk_parity' (equal risk contribution), 'equal', or 'target_weights'.",
    )
    target_weights: list[float] | None = Field(
        default=None,
        description="Explicit target weights when strategy='target_weights'.",
    )
    period: Literal["6mo", "1y", "2y"] = Field(default="1y")
    currency: str = Field(default="GBP", max_length=8)


# ── HITL Approval-Gated Write Tool Schemas ────────────────────────────────────


class UpdateFocusTickersArgs(BaseModel):
    tickers: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Complete list of priority tickers to pin in Focus Watchlist.",
    )


class UpdateAlertThresholdArgs(BaseModel):
    daily_move_alert_pct: float | None = Field(
        default=None,
        ge=0.5,
        le=20.0,
        description="Daily move warning threshold in percent (e.g. 1.5 or 2.5).",
    )
    daily_move_strong_pct: float | None = Field(
        default=None,
        ge=1.0,
        le=30.0,
        description="Strong alert daily move threshold in percent (e.g. 3.0 or 5.0).",
    )
    reversal_pct: float | None = Field(
        default=None,
        ge=0.5,
        le=15.0,
        description="Intraday reversal alert threshold in percent.",
    )


class SaveRebalancePlanArgs(BaseModel):
    strategy: Literal["equal", "risk_parity", "target_weights"] = Field(default="risk_parity")
    cash_amount: float = Field(..., gt=0.0, le=1_000_000.0)
    currency: str = Field(default="GBP", max_length=8)
    orders: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="Buy-only order checklist items (each with ticker and buy_amount).",
    )
    summary: str = Field(default="", max_length=1000)


# ── Tool Handlers ─────────────────────────────────────────────────────────────


def _handle_backtest_portfolio(args: BacktestArgs, ctx: ToolContext) -> Any:
    chosen = [
        str(t).upper().strip()
        for t in (args.tickers or ctx.watchlist[:6] or ["VUAG", "XNAQ"])
        if str(t).strip()
    ][:12]
    fetch_list = list(chosen)
    bm = str(args.benchmark or "").upper().strip()
    if bm and bm not in fetch_list:
        fetch_list.append(bm)

    prices_df = fetch_close_matrix(fetch_list, period=args.period)
    if prices_df.empty or len(prices_df) < 15:
        return {"error": f"Insufficient historical price data for backtest: {chosen}"}

    port_cols = [c for c in chosen if c in prices_df.columns]
    if not port_cols:
        return {"error": f"None of the requested tickers returned history: {chosen}"}

    bm_series = prices_df[bm].rename(bm) if (bm and bm in prices_df.columns) else None
    aligned_weights = (
        args.weights if (args.weights and len(args.weights) == len(port_cols)) else None
    )
    return run_historical_backtest(
        prices_df[port_cols],
        weights=aligned_weights,
        benchmark_series=bm_series,
        initial_capital=args.initial_capital,
        monthly_dca=args.monthly_dca,
        rebalance_freq=args.rebalance_freq,
    )


def _handle_plan_rebalance(args: PlanRebalanceArgs, ctx: ToolContext) -> Any:
    # Prefer live read-only broker holdings if user did not pass custom tickers/values
    tickers: list[str]
    current_values: list[float]
    currency = args.currency

    if args.tickers:
        tickers = [t.upper().strip() for t in args.tickers if t.strip()][:12]
        if args.current_values and len(args.current_values) == len(tickers):
            current_values = [float(v) for v in args.current_values]
        elif ctx.broker_holdings:
            val_map = {
                str(p.get("ticker", "")).upper(): float(p.get("market_value") or 0.0)
                for p in ctx.broker_holdings
            }
            current_values = [val_map.get(t, 0.0) for t in tickers]
        else:
            current_values = [0.0 for _ in tickers]
    elif ctx.broker_holdings:
        valid_pos = [p for p in ctx.broker_holdings if p.get("ticker")][:12]
        tickers = [str(p["ticker"]).upper() for p in valid_pos]
        current_values = [float(p.get("market_value") or 0.0) for p in valid_pos]
        if valid_pos and valid_pos[0].get("currency"):
            currency = str(valid_pos[0]["currency"])
    else:
        tickers = [t.upper().strip() for t in (ctx.watchlist[:6] or ["VUAG", "XNAQ"])]
        current_values = [0.0 for _ in tickers]

    cov_daily = None
    if args.strategy == "risk_parity" and len(tickers) >= 2:
        prices_df = fetch_close_matrix(tickers, period=args.period)
        if not prices_df.empty and len(prices_df) >= 15:
            present = [t for t in tickers if t in prices_df.columns]
            if len(present) == len(tickers):
                log_ret = compute_log_returns(prices_df[tickers])
                cov_daily = shrink_covariance(log_ret.to_numpy(dtype=float))

    return compute_incremental_rebalance_plan(
        tickers,
        current_values,
        new_cash=args.new_cash,
        strategy=args.strategy,
        target_weights=args.target_weights,
        cov_daily=cov_daily,
        currency=currency,
    )


def _handle_update_focus_tickers(args: UpdateFocusTickersArgs, ctx: ToolContext) -> Any:
    cleaned = list(dict.fromkeys(t.upper().strip() for t in args.tickers if t.strip()))
    cb = ctx.action_callbacks.get("set_focus_tickers")
    if cb is not None:
        saved = cb(cleaned)
        return {"ok": True, "focus_tickers": saved, "persisted": True}
    return {"ok": True, "focus_tickers": cleaned, "persisted": False}


def _handle_update_alert_threshold(args: UpdateAlertThresholdArgs, ctx: ToolContext) -> Any:
    updates: dict[str, float] = {}
    if args.daily_move_alert_pct is not None:
        updates["daily_move_alert_pct"] = float(args.daily_move_alert_pct)
    if args.daily_move_strong_pct is not None:
        updates["daily_move_strong_pct"] = float(args.daily_move_strong_pct)
    if args.reversal_pct is not None:
        updates["reversal_pct"] = float(args.reversal_pct)
    if not updates:
        return {"error": "Provide at least one alert threshold field to update."}

    cb = ctx.action_callbacks.get("update_alert_settings")
    if cb is not None:
        return {"ok": True, "settings": cb(updates), "updated_fields": list(updates.keys())}

    current = load_settings(MONITOR_SETTINGS_FILE)
    current.update(updates)
    save_json(MONITOR_SETTINGS_FILE, current)
    return {"ok": True, "settings": current, "updated_fields": list(updates.keys())}


def _handle_save_rebalance_plan(args: SaveRebalancePlanArgs, ctx: ToolContext) -> Any:
    payload = {
        "strategy": args.strategy,
        "cash_amount": float(args.cash_amount),
        "currency": args.currency,
        "orders": args.orders,
        "summary": args.summary,
        "thread_id": ctx.thread_id,
    }
    cb = ctx.action_callbacks.get("save_rebalance_plan")
    if cb is not None:
        return cb(payload)
    return {"ok": True, "status": "approved", "persisted": False, **payload}


def get_action_tool_specs() -> list[ToolSpec]:
    """Return M5.3 quant research + HITL approval-gated action tool specifications."""
    return [
        ToolSpec(
            name="backtest_portfolio",
            description=(
                "Run a real historical backtest (CAGR, Sharpe, Sortino, Max Drawdown window, optional DCA "
                "and benchmark excess return) over 6mo–5y of historical market prices."
            ),
            args_schema=BacktestArgs,
            handler=_handle_backtest_portfolio,
            permission=ToolPermission.READ_ONLY,
            timeout_seconds=45.0,
        ),
        ToolSpec(
            name="plan_rebalance",
            description=(
                "Compute a buy-only tax-efficient incremental cash allocation plan (Risk Parity, Equal, "
                "or Target Weights) using live Trading 212 holdings or custom balances."
            ),
            args_schema=PlanRebalanceArgs,
            handler=_handle_plan_rebalance,
            permission=ToolPermission.READ_ONLY,
            timeout_seconds=45.0,
        ),
        ToolSpec(
            name="update_focus_tickers",
            description=(
                "Update the user's pinned Focus Watchlist tickers. "
                "STATE-MUTATING ACTION: requires explicit human approval (HITL) before execution."
            ),
            args_schema=UpdateFocusTickersArgs,
            handler=_handle_update_focus_tickers,
            permission=ToolPermission.REQUIRES_APPROVAL,
        ),
        ToolSpec(
            name="update_alert_threshold",
            description=(
                "Modify monitoring alert thresholds (daily_move_alert_pct, daily_move_strong_pct, reversal_pct). "
                "STATE-MUTATING ACTION: requires explicit human approval (HITL) before execution."
            ),
            args_schema=UpdateAlertThresholdArgs,
            handler=_handle_update_alert_threshold,
            permission=ToolPermission.REQUIRES_APPROVAL,
        ),
        ToolSpec(
            name="save_rebalance_plan",
            description=(
                "Persist an advisory buy-only incremental rebalance plan checklist (never auto-trades). "
                "STATE-MUTATING ACTION: requires explicit human approval (HITL) before execution."
            ),
            args_schema=SaveRebalancePlanArgs,
            handler=_handle_save_rebalance_plan,
            permission=ToolPermission.REQUIRES_APPROVAL,
        ),
    ]
