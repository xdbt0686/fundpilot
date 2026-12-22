"""Built-in FundPilot read-only analysis, RAG, and CUDA quant tools with Pydantic schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from fundpilot.agent.tools.actions import get_action_tool_specs
from fundpilot.agent.tools.registry import ToolContext, ToolPermission, ToolRegistry, ToolSpec
from fundpilot.agent.tools.research import get_research_tool_specs
from fundpilot.ml.router import extract_tickers

# ── Pydantic Tool Input Schemas ───────────────────────────────────────────────


class EmptyArgs(BaseModel):
    """Schema for parameterless tools."""


class TickersArgs(BaseModel):
    tickers: list[str] | None = Field(
        default=None,
        description="Optional list of ticker symbols (e.g. ['VUAG', 'XNAQ']). Defaults to active watchlist.",
    )


class CompareArgs(BaseModel):
    ticker_a: str | None = Field(default=None, description="First ticker symbol to compare.")
    ticker_b: str | None = Field(default=None, description="Second ticker symbol to compare.")
    task_hint: str = Field(default="", description="Optional natural-language hint for ticker extraction.")


class SingleTickerArgs(BaseModel):
    ticker: str | None = Field(default=None, description="Target ETF or stock ticker symbol.")
    task_hint: str = Field(default="", description="Optional natural-language hint for ticker extraction.")


class HistoryArgs(BaseModel):
    ticker: str | None = Field(default=None, description="Target ticker symbol.")
    period: Literal["1mo", "3mo", "6mo", "1y", "2y", "5y"] = Field(
        default="3mo",
        description="Historical lookback period.",
    )
    task_hint: str = Field(default="", description="Optional natural-language hint for ticker extraction.")


class NewsRagArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Financial news, ETF factsheet, fee, or macro research query.",
    )
    ticker: str | None = Field(
        default=None,
        description="Optional ticker filter (e.g. 'VUAG', 'NVDA') to narrow evidence retrieval.",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Number of ranked evidence chunks to return.")


class RiskSimArgs(BaseModel):
    tickers: list[str] | None = Field(
        default=None,
        description="Portfolio tickers (2-12 symbols). Defaults to active watchlist or broker holdings.",
    )
    weights: list[float] | None = Field(
        default=None,
        description="Optional portfolio weights corresponding to tickers (auto-normalized).",
    )
    period: Literal["3mo", "6mo", "1y", "2y", "5y"] = Field(
        default="1y",
        description="Historical calibration window for GARCH(1,1) and covariance shrinkage.",
    )
    n_paths: int = Field(
        default=50_000,
        ge=1_000,
        le=200_000,
        description="Number of Monte Carlo paths to simulate on GPU/CPU.",
    )
    horizon_days: int = Field(
        default=252,
        ge=21,
        le=504,
        description="Forward simulation horizon in trading days (252 ≈ 1 year).",
    )
    model: Literal["garch_t", "normal_gbm"] = Field(
        default="garch_t",
        description="Risk model: 'garch_t' (Multivariate Student-t + GARCH(1,1)) or 'normal_gbm'.",
    )
    task_hint: str = Field(default="", description="Optional hint for ticker extraction.")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _resolve_ticker(explicit: str | None, task_hint: str, watchlist: list[str]) -> str:
    clean = str(explicit or "").upper().strip()
    if clean:
        return clean
    if task_hint:
        found = extract_tickers(task_hint, watchlist)
        if found:
            return found[0]
    return watchlist[0] if watchlist else "VUAG"


# ── Tool Handlers ─────────────────────────────────────────────────────────────


def _handle_poll(_args: EmptyArgs, ctx: ToolContext) -> Any:
    return ctx.current_poll


def _handle_overlap(args: TickersArgs, ctx: ToolContext) -> Any:
    from fundpilot.analytics.overlap import analyze_watchlist_overlap

    tickers = [t.upper().strip() for t in (args.tickers or ctx.watchlist) if str(t).strip()]
    return analyze_watchlist_overlap(tickers)


def _handle_compare(args: CompareArgs, ctx: ToolContext) -> Any:
    from fundpilot.analytics.compare import compare_etfs

    ta = str(args.ticker_a or "").upper().strip()
    tb = str(args.ticker_b or "").upper().strip()
    if not ta or not tb:
        found = extract_tickers(args.task_hint, ctx.watchlist) if args.task_hint else []
        ta = ta or (found[0] if len(found) > 0 else (ctx.watchlist[0] if ctx.watchlist else "VUAG"))
        tb = tb or (
            found[1]
            if len(found) > 1
            else (ctx.watchlist[1] if len(ctx.watchlist) > 1 else "CSP1")
        )
    return compare_etfs(ta, tb, ctx.current_poll)


def _handle_portfolio(args: TickersArgs, ctx: ToolContext) -> Any:
    from fundpilot.analytics.portfolio import analyze_portfolio

    tickers = [t.upper().strip() for t in (args.tickers or ctx.watchlist) if str(t).strip()]
    return analyze_portfolio(tickers, ctx.current_poll)


def _handle_profile(args: SingleTickerArgs, ctx: ToolContext) -> Any:
    from fundpilot.data.static_provider import get_etf_profile

    ticker = _resolve_ticker(args.ticker, args.task_hint, ctx.watchlist)
    return get_etf_profile(ticker) or {"error": f"Profile not found for {ticker}"}


def _handle_recommend(_args: EmptyArgs, ctx: ToolContext) -> Any:
    from fundpilot.rules.recommendation_rules import evaluate_all

    return evaluate_all(ctx.current_poll, lang=ctx.lang)


def _handle_alert(_args: EmptyArgs, ctx: ToolContext) -> Any:
    from fundpilot.rules.trigger_rules import evaluate_triggers

    return evaluate_triggers(ctx.current_poll)


def _handle_history(args: HistoryArgs, ctx: ToolContext) -> Any:
    from fundpilot.analytics.chart import get_history_summary

    ticker = _resolve_ticker(args.ticker, args.task_hint, ctx.watchlist)
    return get_history_summary(ticker, period=args.period)


def _handle_chart(args: HistoryArgs, ctx: ToolContext) -> Any:
    from fundpilot.analytics.chart import get_history_summary, plot_kline

    ticker = _resolve_ticker(args.ticker, args.task_hint, ctx.watchlist)
    summary = get_history_summary(ticker, period=args.period)
    try:
        path = plot_kline(ticker, period=args.period, show=False, save=True)
        summary["chart_saved"] = str(path) if path else None
    except Exception as exc:
        summary["chart_error"] = str(exc)
    return summary


def _handle_news_rag(args: NewsRagArgs, _ctx: ToolContext) -> Any:
    from fundpilot.rag.retriever import get_retriever

    ticker = str(args.ticker or "").upper().strip() or None
    retrieval = get_retriever().search(args.query.strip(), top_k=args.top_k, ticker=ticker)
    return retrieval.to_dict()


def _handle_risk_sim(args: RiskSimArgs, ctx: ToolContext) -> Any:
    from fundpilot.quant.metrics import (
        compute_asset_risk_metrics,
        compute_correlation_matrix,
        compute_log_returns,
        fetch_close_matrix,
    )
    from fundpilot.quant.monte_carlo import (
        simulate_efficient_frontier,
        simulate_garch_t_mc,
        simulate_portfolio_mc,
    )
    from fundpilot.quant.risk_models import (
        compute_risk_contributions,
        fit_garch_t_params,
        run_stress_tests,
        shrink_covariance,
    )

    raw_tickers = (
        args.tickers
        or (extract_tickers(args.task_hint, ctx.watchlist) if args.task_hint else [])
        or ctx.watchlist[:6]
    )
    tickers = [str(t).upper().strip() for t in raw_tickers if str(t).strip()][:12]
    prices_df = fetch_close_matrix(tickers, period=args.period)
    if prices_df.empty or len(prices_df) < 15:
        return {"error": f"Insufficient historical data for {tickers}"}

    log_ret = compute_log_returns(prices_df)
    cols = list(log_ret.columns)
    cov_shrunk = shrink_covariance(log_ret.to_numpy(dtype=float))
    garch_params = fit_garch_t_params(log_ret)

    weights = args.weights if (args.weights and len(args.weights) == len(cols)) else None
    if args.model == "normal_gbm":
        mc = simulate_portfolio_mc(
            cols,
            log_ret.mean().to_numpy(dtype=float),
            log_ret.cov().to_numpy(dtype=float),
            weights=weights,
            n_paths=args.n_paths,
            horizon_days=args.horizon_days,
            backend="auto",
        )
    else:
        mc = simulate_garch_t_mc(
            garch_params,
            weights=weights,
            n_paths=args.n_paths,
            horizon_days=args.horizon_days,
            backend="auto",
        )

    frontier = simulate_efficient_frontier(
        cols, garch_params.mean_daily, cov_shrunk, n_portfolios=30_000, backend="auto"
    )
    return {
        "garch_calibration": garch_params.summary_dict(),
        "monte_carlo": mc.to_dict(),
        "risk_contributions": compute_risk_contributions(
            cols, mc.weights, cov_shrunk, tail_asset_returns=mc.tail_asset_returns
        ),
        "stress_tests": run_stress_tests(cols, mc.weights, cov_shrunk),
        "efficient_frontier": frontier,
        "correlation": compute_correlation_matrix(prices_df),
        "asset_metrics": compute_asset_risk_metrics(prices_df),
    }


# ── Default Registry Factory ──────────────────────────────────────────────────


def build_default_registry() -> ToolRegistry:
    """Create a ToolRegistry preloaded with all built-in FundPilot tools."""
    reg = ToolRegistry()
    specs = [
        ToolSpec(
            name="poll",
            description="Get latest live price snapshot, daily % change, and market status for all watchlist assets.",
            args_schema=EmptyArgs,
            handler=_handle_poll,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="overlap",
            description="Analyze index & regional overlap across multiple ETFs to detect duplicate exposure.",
            args_schema=TickersArgs,
            handler=_handle_overlap,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="compare",
            description="Compare two ETFs side-by-side on TER fees, distribution policy, index, currency, and daily move.",
            args_schema=CompareArgs,
            handler=_handle_compare,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="portfolio",
            description="Summarize overall watchlist/portfolio structure, asset categories, and live market performance.",
            args_schema=TickersArgs,
            handler=_handle_portfolio,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="profile",
            description="Retrieve structured ETF static profile (ISIN, TER, index, issuer, distribution, UCITS details).",
            args_schema=SingleTickerArgs,
            handler=_handle_profile,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="recommend",
            description="Run deterministic rule-based technical scoring and buy/hold/caution signals across watchlist.",
            args_schema=EmptyArgs,
            handler=_handle_recommend,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="alert",
            description="Evaluate active anomaly triggers (large moves, stale data, trend reversals) on latest snapshot.",
            args_schema=EmptyArgs,
            handler=_handle_alert,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="history",
            description="Fetch historical OHLCV summary statistics (period return, high/low, volatility) for one ticker.",
            args_schema=HistoryArgs,
            handler=_handle_history,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="chart",
            description="Fetch historical summary and generate a K-line chart image file for one ticker.",
            args_schema=HistoryArgs,
            handler=_handle_chart,
            permission=ToolPermission.READ_ONLY,
        ),
        ToolSpec(
            name="news_rag",
            description=(
                "Search financial knowledge base & news via Hybrid BM25 + CUDA BGE Dense + Cross-Encoder Rerank "
                "with numbered citations [1][2] and OOD confidence scoring."
            ),
            args_schema=NewsRagArgs,
            handler=_handle_news_rag,
            permission=ToolPermission.READ_ONLY,
            sanitize_external_text=True,
        ),
        ToolSpec(
            name="risk_sim",
            description=(
                "Run CUDA Multivariate Student-t + GARCH(1,1) Monte Carlo portfolio simulation, "
                "Euler volatility/CVaR risk attribution, 4 macro crisis stress tests, and efficient frontier."
            ),
            args_schema=RiskSimArgs,
            handler=_handle_risk_sim,
            permission=ToolPermission.READ_ONLY,
            timeout_seconds=60.0,
        ),
    ]
    for spec in specs:
        reg.register(spec)
    for action_spec in get_action_tool_specs():
        reg.register(action_spec)
    for research_spec in get_research_tool_specs():
        reg.register(research_spec)
    return reg


_DEFAULT_REGISTRY: ToolRegistry | None = None


def get_default_registry() -> ToolRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = build_default_registry()
    return _DEFAULT_REGISTRY
