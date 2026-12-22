"""FundPilot FastAPI backend — REST + SSE Streaming Agent + WebSocket + Observability."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from fundpilot import __version__
from fundpilot.agent.event_agent import EventAgent
from fundpilot.agent.memory import (
    extract_user_memories,
    format_memory_context,
    rank_relevant_memories,
)
from fundpilot.agent.orchestrator import Orchestrator
from fundpilot.agent.runtime import AgentRuntime
from fundpilot.agent.state import AgentState
from fundpilot.analytics.chart import plot_kline
from fundpilot.api.process_manager import MonitorProcessManager
from fundpilot.api.schemas import (
    AgentMemoryCreateRequest,
    AgentResumeRequest,
    AgentRunRequest,
    AskRequest,
    BacktestRequest,
    ChartRequest,
    FilingUploadRequest,
    FocusTickersRequest,
    InspectRequest,
    RagIngestRequest,
    RebalancePlanRequest,
    RecommendRequest,
    RiskSimRequest,
    Trading212ConfigRequest,
    Trading212SyncRequest,
)
from fundpilot.api.security import SlidingWindowRateLimiter, verify_write_token
from fundpilot.config import (
    FRONTEND_DIR,
    LAST_SNAPSHOT_FILE,
    MONITOR_STATE_FILE,
    RAG_INDEX_DIR,
    add_tickers_to_watchlist,
    get_t212_config,
    load_json,
    load_settings,
    load_watchlist,
    save_t212_config,
    utc_now_iso,
)
from fundpilot.data.filings import list_local_filings, save_uploaded_filing
from fundpilot.data.price_provider import fetch_ohlcv_bars
from fundpilot.data.trading212 import Trading212Client, Trading212Error
from fundpilot.db.repository import FundPilotRepository
from fundpilot.db.session import DatabaseManager, get_db_manager
from fundpilot.infra.event_bus import BaseEventBus, create_event_bus
from fundpilot.llm.client import ask_llm, stream_llm, strip_meta_commentary
from fundpilot.llm.prompts import build_recommend_prompt, get_recommend_system
from fundpilot.ml.router import Router
from fundpilot.monitor.poller import get_fresh_or_poll, poll_once
from fundpilot.quant.backtest import (
    compute_incremental_rebalance_plan,
    run_historical_backtest,
)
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
from fundpilot.rag.ingest import (
    build_etf_profile_documents,
    fetch_watchlist_news,
    load_local_markdown_documents,
)
from fundpilot.rag.retriever import HybridRetriever, RetrievalMode, get_retriever
from fundpilot.rag.semantic_cache import SemanticCache
from fundpilot.rules.recommendation_rules import evaluate_all
from fundpilot.rules.trigger_rules import evaluate_triggers

logger = logging.getLogger(__name__)


def _snapshot_mtime() -> float | None:
    try:
        return LAST_SNAPSHOT_FILE.stat().st_mtime if LAST_SNAPSHOT_FILE.exists() else None
    except OSError:
        return None


def _sse_format(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(
    process_manager: MonitorProcessManager | None = None,
    db_manager: DatabaseManager | None = None,
    retriever: HybridRetriever | None = None,
    semantic_cache: SemanticCache | None = None,
    event_bus: BaseEventBus | None = None,
    agent_runtime: AgentRuntime | None = None,
) -> FastAPI:
    """Create and configure the FundPilot FastAPI application."""
    manager = process_manager or MonitorProcessManager()
    db = db_manager or get_db_manager()
    repo = FundPilotRepository(db)
    bus = event_bus or create_event_bus()
    rag_retriever = retriever
    sem_cache = semantic_cache
    v3_runtime = agent_runtime
    rate_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60.0)

    def _get_runtime() -> AgentRuntime:
        nonlocal v3_runtime
        if v3_runtime is None:
            v3_runtime = AgentRuntime()
        return v3_runtime

    def _get_rag() -> HybridRetriever:
        nonlocal rag_retriever
        if rag_retriever is None:
            rag_retriever = get_retriever()
        return rag_retriever

    def _get_cache() -> SemanticCache:
        nonlocal sem_cache
        if sem_cache is None:
            sem_cache = SemanticCache(embedder=_get_rag().embedder)
        return sem_cache

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await db.init_db()
        try:
            yield
        finally:
            manager.shutdown()
            await bus.close()
            await db.close()

    application = FastAPI(
        title="FundPilot API",
        version=__version__,
        docs_url="/api/docs",
        lifespan=lifespan,
    )
    application.state.monitor_manager = manager
    application.state.db = db
    application.state.repo = repo
    application.state.event_bus = bus

    if FRONTEND_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    # ── Static entry & health ─────────────────────────────────────────────────

    @application.get("/", include_in_schema=False)
    async def index():
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(404, "Frontend index.html not found")
        return FileResponse(str(index_file))

    @application.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "version": __version__,
            "event_bus": bus.backend_name,
            "ts": utc_now_iso(),
        }

    # ── Watchlist, settings, snapshot, alerts ─────────────────────────────────

    @application.get("/api/watchlist")
    async def get_watchlist():
        return {"tickers": load_watchlist()}

    @application.get("/api/focus")
    async def get_focus_tickers():
        return {"tickers": await repo.list_focus_tickers()}

    @application.post("/api/focus/{ticker}/toggle")
    async def toggle_focus_ticker(ticker: str):
        norm = ticker.upper().strip()
        if not norm:
            raise HTTPException(400, "ticker cannot be empty")
        focused, all_focused = await repo.toggle_focus_ticker(norm)
        return {"ticker": norm, "focused": focused, "tickers": all_focused}

    @application.put("/api/focus")
    async def put_focus_tickers(req: FocusTickersRequest):
        saved = await repo.set_focus_tickers(req.tickers)
        return {"tickers": saved}

    # ── Trading 212 Read-Only Broker Sync ─────────────────────────────────────

    @application.get("/api/broker/t212/status")
    async def t212_status():
        cfg = get_t212_config()
        portfolio = await repo.get_broker_portfolio("trading212")
        return {
            "configured": bool(cfg["api_key"]),
            "has_secret": bool(cfg["api_secret"]),
            "env": cfg["env"],
            "positions_count": len(portfolio["positions"]),
            "synced_at": portfolio["synced_at"],
        }

    @application.get("/api/broker/t212/portfolio")
    async def t212_portfolio():
        cfg = get_t212_config()
        data = await repo.get_broker_portfolio("trading212")
        return {
            "configured": bool(cfg["api_key"]),
            "env": cfg["env"],
            **data,
        }

    @application.post("/api/broker/t212/config", dependencies=[Depends(verify_write_token)])
    async def t212_save_config(req: Trading212ConfigRequest):
        """Save read-only T212 credentials to local .env and hot-reload (never echoes secrets)."""
        saved = save_t212_config(
            env=req.env,
            api_key=req.api_key,
            api_secret=req.api_secret,
        )
        return {"ok": True, **saved}

    @application.post("/api/broker/t212/sync")
    async def t212_sync(req: Trading212SyncRequest):
        try:
            client = Trading212Client()
            if not client.is_configured:
                raise HTTPException(
                    400,
                    "Trading 212 API credentials not configured. Copy .env.example to .env and set TRADING212_API_KEY & TRADING212_API_SECRET.",
                )

            synced = await asyncio.to_thread(client.sync_snapshot)
            positions = synced["positions"]
            account = synced["account"]
            saved_count = await repo.save_broker_sync(
                broker="trading212",
                account=account,
                positions=positions,
            )

            pos_tickers = [p["ticker"] for p in positions if p.get("ticker")]
            if req.sync_watchlist and pos_tickers:
                add_tickers_to_watchlist(pos_tickers)
            if req.pin_to_focus and pos_tickers:
                existing_focus = await repo.list_focus_tickers()
                await repo.set_focus_tickers(existing_focus + pos_tickers)

            _get_cache().clear()
            return {
                "ok": True,
                "saved_positions": saved_count,
                **synced,
            }
        except HTTPException:
            raise
        except Trading212Error as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("/api/broker/t212/sync failed")
            raise HTTPException(500, str(exc)) from exc

    @application.get("/api/settings")
    async def get_settings():
        return load_settings()

    @application.get("/api/snapshot")
    async def get_snapshot():
        snapshot = load_json(LAST_SNAPSHOT_FILE, {})
        return snapshot if isinstance(snapshot, dict) else {}

    @application.post("/api/refresh")
    async def refresh_snapshot():
        try:
            watchlist = load_watchlist()
            snapshot = await asyncio.to_thread(
                poll_once, watchlist, persist_cache=True, persist_snapshot=True
            )
            await repo.save_poll_snapshot(snapshot)
            await bus.cache_snapshot(snapshot)
            await bus.publish("snapshot", snapshot)
            # Invalidate semantic cache so subsequent Q&A reflects freshly polled prices
            _get_cache().clear()
            return snapshot
        except Exception as exc:
            logger.exception("Refresh snapshot failed")
            raise HTTPException(500, str(exc)) from exc

    @application.get("/api/alerts")
    async def get_alerts():
        snapshot = load_json(LAST_SNAPSHOT_FILE, {})
        state = load_json(MONITOR_STATE_FILE, {})
        settings = load_settings()
        if not isinstance(snapshot, dict) or not snapshot:
            return {"events": [], "market_summary": {}}
        try:
            return evaluate_triggers(
                current_poll=snapshot,
                last_snapshot=None,
                state=state if isinstance(state, dict) else {},
                config=settings,
            )
        except Exception as exc:
            logger.warning("Alert evaluation error: %s", exc)
            return {"events": [], "error": str(exc)}

    # ── Observability & Persisted History ─────────────────────────────────────

    @application.get("/api/runs")
    async def list_runs(limit: int = Query(default=20, ge=1, le=200)):
        return {"runs": await repo.list_agent_runs(limit=limit)}

    @application.get("/api/metrics")
    async def get_metrics():
        return await repo.get_observability_metrics()

    @application.get("/api/alerts/history")
    async def list_alert_history(limit: int = Query(default=50, ge=1, le=500)):
        return {"alerts": await repo.list_recent_alerts(limit=limit)}

    @application.get("/api/snapshots/history/{ticker}")
    async def list_snapshot_history(
        ticker: str,
        limit: int = Query(default=100, ge=1, le=1000),
    ):
        return {
            "ticker": ticker.upper(),
            "history": await repo.get_price_history(ticker.upper(), limit=limit),
        }

    # ── Quantitative Risk & CUDA Monte Carlo Endpoints ────────────────────────

    @application.get("/api/quant/correlation")
    async def quant_correlation(
        tickers: str | None = Query(default=None, description="Comma-separated ticker list"),
        period: str = Query(default="6mo"),
    ):
        try:
            if tickers:
                chosen = [t.upper().strip() for t in tickers.split(",") if t.strip()][:15]
            else:
                focus = await repo.list_focus_tickers()
                chosen = focus[:12] if len(focus) >= 2 else load_watchlist()[:8]

            def _compute():
                prices_df = fetch_close_matrix(chosen, period=period)
                if prices_df.empty or len(prices_df) < 10:
                    return {"tickers": [], "matrix": [], "asset_metrics": {}, "trading_days": 0}
                return {
                    **compute_correlation_matrix(prices_df),
                    "asset_metrics": compute_asset_risk_metrics(prices_df),
                }

            return await asyncio.to_thread(_compute)
        except Exception as exc:
            logger.exception("/api/quant/correlation failed")
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/quant/risk")
    async def quant_risk_simulation(req: RiskSimRequest):
        """Run correlated Monte Carlo VaR/CVaR, Efficient Frontier, and real correlation matrix."""
        try:
            weight_map: dict[str, float] | None = None
            weight_source = "equal"

            if req.tickers:
                chosen = [t.upper().strip() for t in req.tickers if t.strip()][:15]
                if req.weights and len(req.weights) == len(chosen):
                    weight_map = dict(zip(chosen, req.weights, strict=True))
                    weight_source = "custom"
            elif req.use_broker_weights:
                broker_pf = await repo.get_broker_portfolio("trading212")
                broker_pos = [p for p in broker_pf["positions"] if p.get("market_value", 0) > 0][:15]
                if len(broker_pos) < 2:
                    raise ValueError(
                        "Need at least 2 synced Trading 212 positions with positive market value. Sync Trading 212 first."
                    )
                chosen = [p["ticker"] for p in broker_pos]
                weight_map = {p["ticker"]: float(p["weight"]) for p in broker_pos}
                weight_source = "trading212"
            else:
                focus = await repo.list_focus_tickers()
                chosen = focus[:12] if len(focus) >= 2 else load_watchlist()[:6]

            def _compute():
                prices_df = fetch_close_matrix(chosen, period=req.period)
                if prices_df.empty or len(prices_df) < 15:
                    raise ValueError(f"Insufficient historical price data for {chosen}")
                log_ret = compute_log_returns(prices_df)
                cols = list(log_ret.columns)
                cov_shrunk = shrink_covariance(log_ret.to_numpy(dtype=float))
                garch_params = fit_garch_t_params(log_ret)

                aligned_weights = (
                    [weight_map[c] for c in cols]
                    if (weight_map is not None and all(c in weight_map for c in cols))
                    else None
                )

                if req.model == "garch_t":
                    mc = simulate_garch_t_mc(
                        garch_params,
                        weights=aligned_weights,
                        n_paths=req.n_paths,
                        horizon_days=req.horizon_days,
                        backend=req.backend,
                        precision=req.precision,
                    )
                    normal_ref = simulate_portfolio_mc(
                        cols,
                        garch_params.mean_daily,
                        cov_shrunk,
                        weights=aligned_weights,
                        n_paths=min(req.n_paths, 50_000),
                        horizon_days=req.horizon_days,
                        backend=req.backend,
                        precision=req.precision,
                    )
                else:
                    mc = simulate_portfolio_mc(
                        cols,
                        garch_params.mean_daily,
                        cov_shrunk,
                        weights=aligned_weights,
                        n_paths=req.n_paths,
                        horizon_days=req.horizon_days,
                        backend=req.backend,
                        precision=req.precision,
                    )
                    normal_ref = mc

                frontier = simulate_efficient_frontier(
                    cols, garch_params.mean_daily, cov_shrunk, n_portfolios=50_000, backend=req.backend
                )
                current_weights = {
                    t: round(float(w), 4) for t, w in zip(mc.tickers, mc.weights, strict=True)
                }
                opt_weights = frontier["max_sharpe"]["weights"]
                rebalance_delta = {
                    t: round(float(opt_weights.get(t, 0.0)) - float(current_weights.get(t, 0.0)), 4)
                    for t in mc.tickers
                }
                w_vec = [float(w) for w in mc.weights]
                risk_contributions = compute_risk_contributions(
                    cols,
                    w_vec,
                    cov_shrunk,
                    tail_asset_returns=mc.tail_asset_returns,
                )
                stress_tests = run_stress_tests(cols, w_vec, cov_shrunk)

                return {
                    "period": req.period,
                    "model": req.model,
                    "garch_calibration": garch_params.summary_dict(),
                    "weight_source": weight_source,
                    "current_weights": current_weights,
                    "rebalance_delta_to_max_sharpe": rebalance_delta,
                    "trading_days": len(log_ret),
                    "monte_carlo": mc.to_dict(),
                    "normal_baseline": {
                        "var_95_pct": round(normal_ref.var_95_pct, 2),
                        "cvar_95_pct": round(normal_ref.cvar_95_pct, 2),
                        "var_99_pct": round(normal_ref.var_99_pct, 2),
                        "cvar_gap_pp": round(mc.cvar_95_pct - normal_ref.cvar_95_pct, 2),
                        "var99_gap_pp": round(mc.var_99_pct - normal_ref.var_99_pct, 2),
                    },
                    "risk_contributions": risk_contributions,
                    "stress_tests": stress_tests,
                    "efficient_frontier": frontier,
                    "correlation": compute_correlation_matrix(prices_df),
                    "asset_metrics": compute_asset_risk_metrics(prices_df),
                }

            return await asyncio.to_thread(_compute)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("/api/quant/risk failed")
            raise HTTPException(500, str(exc)) from exc

    # ── Hybrid RAG Endpoints ──────────────────────────────────────────────────

    @application.get("/api/rag/stats")
    async def rag_stats():
        return {
            "retriever": _get_rag().stats(),
            "semantic_cache": _get_cache().stats(),
        }

    @application.get("/api/rag/search")
    async def rag_search(
        q: str = Query(..., min_length=1),
        mode: Annotated[RetrievalMode, Query()] = "hybrid_rerank",
        top_k: int = Query(default=5, ge=1, le=20),
        ticker: str | None = Query(default=None),
    ):
        result = await asyncio.to_thread(
            _get_rag().search, q, top_k=top_k, mode=mode, ticker=ticker
        )
        return result.to_dict()

    @application.post("/api/rag/ingest")
    async def rag_ingest(req: RagIngestRequest):
        try:
            watchlist = load_watchlist()

            def _collect():
                docs = build_etf_profile_documents() + load_local_markdown_documents()
                if req.include_news:
                    docs.extend(fetch_watchlist_news(watchlist, per_ticker=req.per_ticker))
                chunk_count = _get_rag().index_documents(docs)
                if req.save_index:
                    _get_rag().save(RAG_INDEX_DIR)
                _get_cache().clear()
                return docs, chunk_count

            docs, chunk_count = await asyncio.to_thread(_collect)
            persisted = await repo.upsert_rag_documents(
                [
                    {
                        "doc_id": d.doc_id,
                        "ticker": d.ticker,
                        "title": d.title,
                        "source": d.source,
                        "url": d.url,
                        "published_at": d.published_at,
                        "content": d.content,
                    }
                    for d in docs
                ]
            )
            return {
                "ok": True,
                "documents_indexed": len(docs),
                "new_documents_persisted": persisted,
                "chunks_indexed": chunk_count,
                "stats": _get_rag().stats(),
            }
        except Exception as exc:
            logger.exception("/api/rag/ingest failed")
            raise HTTPException(500, str(exc)) from exc

    # ── AI Actions (Blocking + SSE Streaming) ─────────────────────────────────

    @application.post("/api/ask")
    async def ask_ai(req: AskRequest):
        question = req.question.strip()
        if not question:
            raise HTTPException(400, "question cannot be empty")
        started = time.perf_counter()

        if not req.force_refresh:
            cached, sim = _get_cache().get(question, mode=req.mode, lang=req.lang)
            if cached is not None:
                latency_ms = int((time.perf_counter() - started) * 1000)
                cached["cache_hit"] = True
                cached["cache_similarity"] = sim
                cached["latency_ms"] = latency_ms
                await repo.record_agent_run(
                    mode=cached["mode"],
                    lang=req.lang,
                    question=question,
                    final_answer=cached.get("ai_text", ""),
                    latency_ms=latency_ms,
                    intent=cached.get("intent"),
                    plan=cached.get("plan"),
                    attempts=int(cached.get("attempts", 1)),
                    critic_passed=cached.get("critic_passed"),
                )
                return cached

        try:
            watchlist = load_watchlist()
            broker_pf = await repo.get_broker_portfolio("trading212")
            broker_context = (
                {
                    "account": broker_pf["account"],
                    "positions": [
                        {
                            "ticker": p["ticker"],
                            "weight_pct": round(p["weight"] * 100.0, 2),
                            "quantity": p["quantity"],
                            "avg_price": p["avg_price"],
                            "current_price": p["current_price"],
                            "pnl_pct": p["pnl_pct"],
                            "ppl": p["ppl"],
                        }
                        for p in broker_pf["positions"][:15]
                    ],
                }
                if broker_pf["positions"]
                else None
            )

            def _run() -> dict[str, Any]:
                poll = get_fresh_or_poll(watchlist, force=req.force_refresh)
                if req.mode == "agent":
                    result = Orchestrator().run(
                        question=question,
                        current_poll=poll,
                        watchlist=watchlist,
                        lang=req.lang,
                    )
                    return {
                        "mode": "agent",
                        "ai_text": result.get("final_answer") or "（无回答）",
                        "plan": result.get("plan", []),
                        "dag_layers": result.get("dag_layers", []),
                        "attempts": result.get("attempts", 1),
                        "critic_passed": result.get("critic_passed", False),
                        "cache_hit": False,
                        "snapshot": poll,
                    }

                route = Router(watchlist).route(question, poll)
                extra_ctx = dict(route.get("extra_context") or {})
                if broker_context is not None:
                    extra_ctx["trading212_portfolio"] = broker_context
                result = EventAgent().answer_user_question(
                    user_question=question,
                    current_poll=poll,
                    extra_context=extra_ctx,
                    lang=req.lang,
                )
                return {
                    "mode": "fast",
                    "intent": route.get("intent", "ask"),
                    "ai_text": result.get("ai_text") or "（无回答）",
                    "cache_hit": False,
                    "snapshot": poll,
                }

            payload = await asyncio.to_thread(_run)
            latency_ms = int((time.perf_counter() - started) * 1000)
            payload["latency_ms"] = latency_ms
            _get_cache().put(question, payload, mode=req.mode, lang=req.lang)

            await repo.record_agent_run(
                mode=payload["mode"],
                lang=req.lang,
                question=question,
                final_answer=payload["ai_text"],
                latency_ms=latency_ms,
                intent=payload.get("intent"),
                plan=payload.get("plan"),
                attempts=int(payload.get("attempts", 1)),
                critic_passed=payload.get("critic_passed"),
            )
            return payload
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("/api/ask failed")
            await repo.record_agent_run(
                mode=req.mode,
                lang=req.lang,
                question=question,
                final_answer="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=str(exc),
            )
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/ask/stream")
    async def ask_ai_stream(req: AskRequest):
        """Stream live agent trace events and token deltas over Server-Sent Events (SSE)."""
        question = req.question.strip()
        if not question:
            raise HTTPException(400, "question cannot be empty")

        async def _event_generator() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            started = time.perf_counter()

            if not req.force_refresh:
                cached, sim = _get_cache().get(question, mode=req.mode, lang=req.lang)
                if cached is not None:
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    cached["cache_hit"] = True
                    cached["cache_similarity"] = sim
                    cached["latency_ms"] = latency_ms
                    yield _sse_format({"type": "cache_hit", "similarity": sim})
                    yield _sse_format({"type": "token", "delta": cached.get("ai_text", "")})
                    await repo.record_agent_run(
                        mode=cached["mode"],
                        lang=req.lang,
                        question=question,
                        final_answer=cached.get("ai_text", ""),
                        latency_ms=latency_ms,
                        intent=cached.get("intent"),
                        plan=cached.get("plan"),
                        attempts=int(cached.get("attempts", 1)),
                        critic_passed=cached.get("critic_passed"),
                    )
                    yield _sse_format({"type": "done", **cached})
                    return

            watchlist = load_watchlist()
            broker_pf = await repo.get_broker_portfolio("trading212")
            broker_context = (
                {
                    "account": broker_pf["account"],
                    "positions": [
                        {
                            "ticker": p["ticker"],
                            "weight_pct": round(p["weight"] * 100.0, 2),
                            "quantity": p["quantity"],
                            "avg_price": p["avg_price"],
                            "current_price": p["current_price"],
                            "pnl_pct": p["pnl_pct"],
                            "ppl": p["ppl"],
                        }
                        for p in broker_pf["positions"][:15]
                    ],
                }
                if broker_pf["positions"]
                else None
            )

            def _push(event: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, event)

            def _worker() -> dict[str, Any]:
                poll = get_fresh_or_poll(watchlist, force=req.force_refresh)
                if req.mode == "agent":
                    result = Orchestrator().run(
                        question=question,
                        current_poll=poll,
                        watchlist=watchlist,
                        lang=req.lang,
                        on_event=_push,
                        stream_fn=stream_llm,
                    )
                    return {
                        "mode": "agent",
                        "ai_text": result.get("final_answer") or "（无回答）",
                        "plan": result.get("plan", []),
                        "dag_layers": result.get("dag_layers", []),
                        "attempts": result.get("attempts", 1),
                        "critic_passed": result.get("critic_passed", False),
                        "snapshot": poll,
                    }

                route = Router(watchlist).route(question, poll)
                extra_ctx = dict(route.get("extra_context") or {})
                if broker_context is not None:
                    extra_ctx["trading212_portfolio"] = broker_context
                rag_hits = (extra_ctx.get("rag_evidence") or {}).get("hits", [])
                _push(
                    {
                        "type": "route",
                        "intent": route.get("intent", "ask"),
                        "tickers": route.get("tickers", []),
                    }
                )
                if rag_hits:
                    _push(
                        {
                            "type": "rag_hits",
                            "id": "route",
                            "count": len(rag_hits),
                            "hits": rag_hits[:5],
                        }
                    )
                agent = EventAgent()
                chunks: list[str] = []
                for delta in agent.stream_user_question(
                    user_question=question,
                    current_poll=poll,
                    extra_context=extra_ctx,
                    lang=req.lang,
                ):
                    chunks.append(delta)
                    _push({"type": "token", "delta": delta})

                final_text = strip_meta_commentary("".join(chunks).strip()) or "（无回答）"
                return {
                    "mode": "fast",
                    "intent": route.get("intent", "ask"),
                    "ai_text": final_text,
                    "rag_hits": rag_hits[:5],
                    "snapshot": poll,
                }

            result_holder: dict[str, Any] = {}
            error_holder: dict[str, str] = {}

            async def _run_worker() -> None:
                try:
                    result_holder["payload"] = await asyncio.to_thread(_worker)
                except Exception as exc:
                    logger.exception("/api/ask/stream failed")
                    error_holder["error"] = str(exc)
                    _push({"type": "error", "message": str(exc)})
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            worker_task = asyncio.create_task(_run_worker())

            try:
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield _sse_format(event)
            finally:
                await worker_task

            latency_ms = int((time.perf_counter() - started) * 1000)
            if "payload" in result_holder:
                payload = result_holder["payload"]
                payload["latency_ms"] = latency_ms
                payload["cache_hit"] = False
                _get_cache().put(question, payload, mode=req.mode, lang=req.lang)
                await repo.record_agent_run(
                    mode=payload["mode"],
                    lang=req.lang,
                    question=question,
                    final_answer=payload["ai_text"],
                    latency_ms=latency_ms,
                    intent=payload.get("intent"),
                    plan=payload.get("plan"),
                    attempts=int(payload.get("attempts", 1)),
                    critic_passed=payload.get("critic_passed"),
                )
                yield _sse_format({"type": "done", **payload})
            elif "error" in error_holder:
                await repo.record_agent_run(
                    mode=req.mode,
                    lang=req.lang,
                    question=question,
                    final_answer="",
                    latency_ms=latency_ms,
                    error=error_holder["error"],
                )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/api/inspect")
    async def inspect_ai(req: InspectRequest):
        try:
            watchlist = load_watchlist()

            def _run() -> dict[str, Any]:
                poll = get_fresh_or_poll(watchlist, force=req.force_refresh)
                state = load_json(MONITOR_STATE_FILE, {})
                settings = load_settings()
                triggers = evaluate_triggers(
                    current_poll=poll,
                    last_snapshot=None,
                    state=state if isinstance(state, dict) else {},
                    config=settings,
                )
                result = EventAgent().analyze_monitor_cycle(
                    current_poll=poll,
                    trigger_result=triggers,
                    lang=req.lang,
                )
                return {
                    "ai_text": result.get("ai_text") or "（无回答）",
                    "snapshot": poll,
                    "alerts": triggers,
                }

            payload = await asyncio.to_thread(_run)
            await repo.save_poll_snapshot(payload["snapshot"])
            await repo.save_alert_events(payload["alerts"].get("events", []))
            return payload
        except Exception as exc:
            logger.exception("/api/inspect failed")
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/recommend")
    async def recommend_ai(req: RecommendRequest):
        try:
            watchlist = load_watchlist()

            def _run() -> dict[str, Any]:
                poll = get_fresh_or_poll(watchlist, force=req.force_refresh)
                evaluation = evaluate_all(poll, lang=req.lang)
                ai_text = ask_llm(
                    get_recommend_system(req.lang),
                    build_recommend_prompt(evaluation, poll, lang=req.lang),
                )
                ratings = {
                    ticker: {
                        "score": info["score"],
                        "signal": info["signal"],
                        "signal_label": info["signal_label"],
                        "price_snapshot": info.get("price_snapshot", {}),
                    }
                    for ticker, info in evaluation.get("ratings", {}).items()
                }
                return {
                    "ai_text": ai_text or "（无回答）",
                    "ratings": ratings,
                    "snapshot": poll,
                }

            return await asyncio.to_thread(_run)
        except Exception as exc:
            logger.exception("/api/recommend failed")
            raise HTTPException(500, str(exc)) from exc

    # ── Market History & Static Charts ────────────────────────────────────────

    @application.get("/api/history/{ticker}")
    async def get_history(ticker: str, period: str = "3mo"):
        """Return OHLCV bars for TradingView Lightweight Charts using resolved symbols."""
        try:
            symbol, bars = await asyncio.to_thread(fetch_ohlcv_bars, ticker.upper(), period)
            return {
                "ticker": ticker.upper(),
                "symbol": symbol,
                "period": period,
                "bars": bars,
            }
        except Exception as exc:
            logger.exception("/api/history/%s failed", ticker)
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/chart")
    async def generate_chart(req: ChartRequest):
        try:
            path = await asyncio.to_thread(
                plot_kline, req.ticker.upper(), req.period, False, True
            )
            if path and Path(path).exists():
                b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
                return {
                    "success": True,
                    "ticker": req.ticker.upper(),
                    "period": req.period,
                    "image_b64": b64,
                    "path": str(path),
                }
            return {"success": False, "error": "Chart file not found"}
        except Exception as exc:
            logger.exception("/api/chart failed")
            raise HTTPException(500, str(exc)) from exc

    # ── v3.0 Persistent StateGraph Agent, HITL Resume, Backtest & Rebalance ──

    def _build_sync_action_callbacks(loop: asyncio.AbstractEventLoop) -> dict[str, Any]:
        """Bridge async DB persistence into synchronous approved HITL tool handlers safely."""

        def _set_focus(tickers: list[str]) -> list[str]:
            return asyncio.run_coroutine_threadsafe(repo.set_focus_tickers(tickers), loop).result(
                timeout=10
            )

        def _save_plan(payload: dict[str, Any]) -> dict[str, Any]:
            return asyncio.run_coroutine_threadsafe(
                repo.save_rebalance_plan(
                    strategy=str(payload.get("strategy") or "risk_parity"),
                    cash_amount=float(payload.get("cash_amount") or 0.0),
                    currency=str(payload.get("currency") or "GBP"),
                    orders=list(payload.get("orders") or []),
                    summary=str(payload.get("summary") or ""),
                    thread_id=payload.get("thread_id"),
                ),
                loop,
            ).result(timeout=10)

        return {
            "set_focus_tickers": _set_focus,
            "save_rebalance_plan": _save_plan,
        }

    def _build_checkpoint_callback(loop: asyncio.AbstractEventLoop):
        def _save_cp(state: AgentState) -> None:
            asyncio.run_coroutine_threadsafe(
                repo.save_agent_checkpoint(state.to_checkpoint_dict()),
                loop,
            ).result(timeout=10)

        return _save_cp

    @application.post("/api/agent/run")
    async def agent_v3_run(req: AgentRunRequest, request: Request):
        """Run the v3.0 autonomous StateGraph Agent with persistent checkpoints & HITL support."""
        rate_limiter.check_request(request, scope="agent")
        try:
            loop = asyncio.get_running_loop()
            watchlist = load_watchlist()
            poll = await asyncio.to_thread(get_fresh_or_poll, watchlist, req.force_refresh)
            broker_pf = await repo.get_broker_portfolio("trading212")
            broker_pos = broker_pf.get("positions") or []

            prior_messages: list[dict[str, Any]] | None = None
            if req.thread_id:
                existing_cp = await repo.get_latest_checkpoint(req.thread_id)
                if existing_cp and isinstance(existing_cp.get("messages"), list):
                    prior_messages = existing_cp["messages"]

            portfolio_ctx = ""
            if broker_pos:
                top_pos = ", ".join(
                    f"{p['ticker']}({p['weight']*100:.1f}%, {p['market_value']:.0f} {p['currency']})"
                    for p in broker_pos[:8]
                )
                portfolio_ctx = f"Synced Trading 212 holdings: {top_pos}"

            # Auto-extract & persist high-signal long-term user constraints from this turn
            extracted_mems = extract_user_memories(req.question)
            saved_mems: list[dict[str, Any]] = []
            for mem in extracted_mems:
                saved_mems.append(
                    await repo.upsert_agent_memory(
                        memory_key=mem.memory_key,
                        category=mem.category,
                        content=mem.content,
                        source_thread_id=req.thread_id,
                        confidence=mem.confidence,
                    )
                )

            all_memories = await repo.list_agent_memories(limit=100)
            recalled_mems = rank_relevant_memories(
                req.question,
                all_memories,
                embedder=_get_rag().embedder,
                top_k=6,
            )
            memory_ctx = format_memory_context(recalled_mems)

            runtime = _get_runtime()
            result = await asyncio.to_thread(
                runtime.run,
                req.question,
                current_poll=poll,
                watchlist=watchlist,
                lang=req.lang,
                thread_id=req.thread_id,
                prior_messages=prior_messages,
                memory_context=memory_ctx,
                portfolio_context=portfolio_ctx,
                broker_holdings=broker_pos,
                action_callbacks=_build_sync_action_callbacks(loop),
                on_checkpoint=_build_checkpoint_callback(loop),
            )
            result["recalled_memories"] = recalled_mems
            result["saved_memories"] = saved_mems
            await repo.record_agent_run(
                mode="agent_v3",
                lang=req.lang,
                question=req.question,
                final_answer=result.get("final_answer") or f"[{result.get('status')}]",
                latency_ms=int(result.get("latency_ms") or 0),
                attempts=int(result.get("steps") or 1),
                critic_passed=result.get("critic_passed"),
                plan=result.get("tools_used") or [],
            )
            return result
        except Exception as exc:
            logger.exception("/api/agent/run failed")
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/agent/stream")
    async def agent_v3_stream(req: AgentRunRequest, request: Request):
        """Stream real-time v3.0 autonomous StateGraph events (reasoning, tool calls, HITL, final) over SSE."""
        rate_limiter.check_request(request, scope="agent")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _emit(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        async def _producer() -> None:
            try:
                watchlist = load_watchlist()
                poll = await asyncio.to_thread(get_fresh_or_poll, watchlist, req.force_refresh)
                broker_pf = await repo.get_broker_portfolio("trading212")
                broker_pos = broker_pf.get("positions") or []

                prior_messages: list[dict[str, Any]] | None = None
                if req.thread_id:
                    existing_cp = await repo.get_latest_checkpoint(req.thread_id)
                    if existing_cp and isinstance(existing_cp.get("messages"), list):
                        prior_messages = existing_cp["messages"]

                portfolio_ctx = ""
                if broker_pos:
                    top_pos = ", ".join(
                        f"{p['ticker']}({p['weight']*100:.1f}%, {p['market_value']:.0f} {p['currency']})"
                        for p in broker_pos[:8]
                    )
                    portfolio_ctx = f"Synced Trading 212 holdings: {top_pos}"

                extracted_mems = extract_user_memories(req.question)
                saved_mems: list[dict[str, Any]] = []
                for mem in extracted_mems:
                    saved_mems.append(
                        await repo.upsert_agent_memory(
                            memory_key=mem.memory_key,
                            category=mem.category,
                            content=mem.content,
                            source_thread_id=req.thread_id,
                            confidence=mem.confidence,
                        )
                    )

                all_memories = await repo.list_agent_memories(limit=100)
                recalled_mems = rank_relevant_memories(
                    req.question,
                    all_memories,
                    embedder=_get_rag().embedder,
                    top_k=6,
                )
                memory_ctx = format_memory_context(recalled_mems)
                if recalled_mems or saved_mems:
                    _emit(
                        {
                            "type": "memory_sync",
                            "recalled": len(recalled_mems),
                            "saved": len(saved_mems),
                        }
                    )

                runtime = _get_runtime()
                result = await asyncio.to_thread(
                    runtime.run,
                    req.question,
                    current_poll=poll,
                    watchlist=watchlist,
                    lang=req.lang,
                    thread_id=req.thread_id,
                    prior_messages=prior_messages,
                    memory_context=memory_ctx,
                    portfolio_context=portfolio_ctx,
                    broker_holdings=broker_pos,
                    action_callbacks=_build_sync_action_callbacks(loop),
                    on_event=_emit,
                    on_checkpoint=_build_checkpoint_callback(loop),
                )
                result["recalled_memories"] = recalled_mems
                result["saved_memories"] = saved_mems
                await repo.record_agent_run(
                    mode="agent_v3",
                    lang=req.lang,
                    question=req.question,
                    final_answer=result.get("final_answer") or f"[{result.get('status')}]",
                    latency_ms=int(result.get("latency_ms") or 0),
                    attempts=int(result.get("steps") or 1),
                    critic_passed=result.get("critic_passed"),
                    plan=result.get("tools_used") or [],
                )
                await queue.put({"type": "done", "mode": "agent_v3", **result})
            except Exception as exc:
                logger.exception("/api/agent/stream failed")
                await queue.put({"type": "error", "message": str(exc)})
            finally:
                await queue.put(None)

        async def _event_stream() -> AsyncIterator[str]:
            task = asyncio.create_task(_producer())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield _sse_format(item)
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.post(
        "/api/agent/threads/{thread_id}/resume",
        dependencies=[Depends(verify_write_token)],
    )
    async def agent_v3_resume(thread_id: str, req: AgentResumeRequest):
        """Resume a paused WAITING_APPROVAL agent checkpoint after human approval or rejection."""
        latest_cp = await repo.get_latest_checkpoint(thread_id)
        if latest_cp is None:
            raise HTTPException(404, f"Agent thread '{thread_id}' not found")

        state = AgentState.from_checkpoint_dict(latest_cp)
        if state.status.value != "waiting_approval":
            raise HTTPException(
                400,
                f"Thread '{thread_id}' is not waiting for approval (status={state.status.value})",
            )

        try:
            loop = asyncio.get_running_loop()
            poll = await asyncio.to_thread(get_fresh_or_poll, state.watchlist, False)
            broker_pf = await repo.get_broker_portfolio("trading212")
            runtime = _get_runtime()
            result = await asyncio.to_thread(
                runtime.resume,
                state,
                decision=req.decision,
                edited_args=req.edited_args,
                rejection_reason=req.rejection_reason,
                current_poll=poll,
                broker_holdings=broker_pf.get("positions") or [],
                action_callbacks=_build_sync_action_callbacks(loop),
                on_checkpoint=_build_checkpoint_callback(loop),
            )
            return result
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("/api/agent/threads/%s/resume failed", thread_id)
            raise HTTPException(500, str(exc)) from exc

    @application.get("/api/agent/threads")
    async def list_agent_threads(limit: int = Query(default=30, ge=1, le=200)):
        return {"threads": await repo.list_agent_threads(limit=limit)}

    @application.get("/api/agent/threads/{thread_id}")
    async def get_agent_thread(thread_id: str):
        detail = await repo.get_agent_thread_detail(thread_id)
        if detail is None:
            raise HTTPException(404, f"Agent thread '{thread_id}' not found")
        return detail

    @application.delete("/api/agent/threads/{thread_id}")
    async def delete_agent_thread(thread_id: str):
        deleted = await repo.delete_agent_thread(thread_id)
        if not deleted:
            raise HTTPException(404, f"Agent thread '{thread_id}' not found")
        return {"ok": True, "thread_id": thread_id}

    @application.get("/api/rebalance/plans")
    async def list_rebalance_plans(limit: int = Query(default=20, ge=1, le=100)):
        return {"plans": await repo.list_rebalance_plans(limit=limit)}

    @application.get("/api/filings")
    async def list_filings_api(ticker: str | None = Query(default=None)):
        return {"filings": await asyncio.to_thread(list_local_filings, ticker=ticker)}

    @application.post("/api/filings/upload", dependencies=[Depends(verify_write_token)])
    async def upload_filing_api(req: FilingUploadRequest):
        """Upload a financial report PDF/Markdown/TXT filing and optionally index into Hybrid RAG."""
        try:
            raw_bytes = base64.b64decode(req.content_b64, validate=True)
        except Exception as exc:
            raise HTTPException(400, f"Invalid base64 payload: {exc}") from exc

        try:
            saved = await asyncio.to_thread(
                save_uploaded_filing,
                req.filename,
                raw_bytes,
                ticker=req.ticker,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("/api/filings/upload failed")
            raise HTTPException(500, str(exc)) from exc

        chunks_indexed = 0
        if req.index_to_rag and saved.get("text"):
            try:
                from fundpilot.rag.chunker import SourceDocument

                doc = SourceDocument(
                    doc_id=f"filing_{saved['filename']}",
                    title=saved["filename"],
                    content=saved["text"],
                    ticker=saved.get("ticker"),
                    source="Uploaded Financial Filing",
                    published_at=utc_now_iso(),
                )
                ret = _get_rag()
                existing_docs = await repo.list_rag_documents(limit=500)
                await repo.upsert_rag_documents([doc.to_dict()])
                all_docs = [
                    SourceDocument(
                        doc_id=d["doc_id"],
                        title=d["title"],
                        content=d["content"],
                        ticker=d.get("ticker"),
                        source=d.get("source") or "",
                        url=d.get("url") or "",
                        published_at=d.get("published_at"),
                    )
                    for d in existing_docs
                ] + [doc]
                chunks_indexed = await asyncio.to_thread(ret.index_documents, all_docs)
                _get_cache().clear()
            except Exception as exc:
                logger.warning("RAG indexing after filing upload failed: %s", exc)

        return {
            "ok": True,
            "filename": saved["filename"],
            "ticker": saved.get("ticker"),
            "page_count": saved["page_count"],
            "headings": saved["headings"],
            "chunks_indexed": chunks_indexed,
        }

    @application.get("/api/agent/memories")
    async def list_agent_memories(
        category: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        return {"memories": await repo.list_agent_memories(category=category, limit=limit)}

    @application.post("/api/agent/memories", dependencies=[Depends(verify_write_token)])
    async def upsert_agent_memory(req: AgentMemoryCreateRequest):
        saved = await repo.upsert_agent_memory(
            memory_key=req.memory_key,
            category=req.category,
            content=req.content,
            confidence=req.confidence,
        )
        return {"ok": True, "memory": saved}

    @application.delete("/api/agent/memories/{memory_id}", dependencies=[Depends(verify_write_token)])
    async def delete_agent_memory(memory_id: int):
        deleted = await repo.delete_agent_memory(memory_id)
        if not deleted:
            raise HTTPException(404, f"Memory {memory_id} not found")
        return {"ok": True, "id": memory_id}

    @application.post("/api/quant/backtest")
    async def quant_backtest(req: BacktestRequest):
        """Run historical portfolio backtest (CAGR, Sharpe, Sortino, MDD window, DCA & benchmark)."""
        try:
            chosen = [t.upper().strip() for t in (req.tickers or load_watchlist()[:6]) if t.strip()][:12]
            fetch_list = list(chosen)
            bm = str(req.benchmark or "").upper().strip()
            if bm and bm not in fetch_list:
                fetch_list.append(bm)

            def _compute():
                prices_df = fetch_close_matrix(fetch_list, period=req.period)
                if prices_df.empty or len(prices_df) < 15:
                    raise ValueError(f"Insufficient historical data for {chosen}")
                port_cols = [c for c in chosen if c in prices_df.columns]
                if not port_cols:
                    raise ValueError(f"No valid tickers found in history for {chosen}")
                bm_series = prices_df[bm].rename(bm) if (bm and bm in prices_df.columns) else None
                aligned_w = (
                    req.weights if (req.weights and len(req.weights) == len(port_cols)) else None
                )
                return run_historical_backtest(
                    prices_df[port_cols],
                    weights=aligned_w,
                    benchmark_series=bm_series,
                    initial_capital=req.initial_capital,
                    monthly_dca=req.monthly_dca,
                    rebalance_freq=req.rebalance_freq,
                )

            return await asyncio.to_thread(_compute)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("/api/quant/backtest failed")
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/quant/rebalance")
    async def quant_rebalance(req: RebalancePlanRequest):
        """Compute buy-only tax-efficient incremental cash allocation plan."""
        try:
            tickers: list[str]
            current_values: list[float]
            currency = req.currency

            if req.tickers:
                tickers = [t.upper().strip() for t in req.tickers if t.strip()][:12]
                current_values = (
                    [float(v) for v in req.current_values]
                    if (req.current_values and len(req.current_values) == len(tickers))
                    else [0.0 for _ in tickers]
                )
            elif req.use_broker_holdings:
                broker_pf = await repo.get_broker_portfolio("trading212")
                pos = [p for p in broker_pf["positions"] if p.get("ticker")][:12]
                if not pos:
                    raise ValueError("No synced Trading 212 holdings found; pass explicit tickers or sync first.")
                tickers = [str(p["ticker"]).upper() for p in pos]
                current_values = [float(p.get("market_value") or 0.0) for p in pos]
                if pos[0].get("currency"):
                    currency = str(pos[0]["currency"])
            else:
                tickers = load_watchlist()[:6]
                current_values = [0.0 for _ in tickers]

            def _compute():
                cov_daily = None
                if req.strategy == "risk_parity" and len(tickers) >= 2:
                    prices_df = fetch_close_matrix(tickers, period=req.period)
                    if not prices_df.empty and len(prices_df) >= 15 and all(t in prices_df.columns for t in tickers):
                        log_ret = compute_log_returns(prices_df[tickers])
                        cov_daily = shrink_covariance(log_ret.to_numpy(dtype=float))
                return compute_incremental_rebalance_plan(
                    tickers,
                    current_values,
                    new_cash=req.new_cash,
                    strategy=req.strategy,
                    target_weights=req.target_weights,
                    cov_daily=cov_daily,
                    currency=currency,
                )

            return await asyncio.to_thread(_compute)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("/api/quant/rebalance failed")
            raise HTTPException(500, str(exc)) from exc

    # ── Monitor Subprocess Control ────────────────────────────────────────────

    @application.get("/api/monitor/status")
    async def monitor_status():
        return manager.status()

    @application.post("/api/monitor/start")
    async def monitor_start():
        try:
            return manager.start()
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc

    @application.post("/api/monitor/stop")
    async def monitor_stop():
        try:
            return manager.stop()
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc

    # ── Event-Driven WebSocket Push (EventBus + File Fallback) ───────────────

    @application.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        last_mtime: float | None = -1.0
        last_status: dict[str, Any] | None = None

        async with bus.subscribe() as event_queue:
            try:
                while True:
                    pushed_from_bus = False
                    try:
                        ev = await asyncio.wait_for(event_queue.get(), timeout=3.0)
                        if ev.get("type") == "snapshot":
                            await ws.send_json(
                                {
                                    "type": "tick",
                                    "snapshot": ev.get("payload", {}),
                                    "monitor": manager.status(),
                                    "ts": utc_now_iso(),
                                }
                            )
                            last_mtime = _snapshot_mtime()
                            last_status = manager.status()
                            pushed_from_bus = True
                    except TimeoutError:
                        pass

                    if pushed_from_bus:
                        continue

                    mtime = _snapshot_mtime()
                    status = manager.status()
                    if mtime != last_mtime or status != last_status:
                        cached = await bus.get_cached_snapshot()
                        snapshot = cached if cached is not None else load_json(LAST_SNAPSHOT_FILE, {})
                        await ws.send_json(
                            {
                                "type": "tick",
                                "snapshot": snapshot if isinstance(snapshot, dict) else {},
                                "monitor": status,
                                "ts": utc_now_iso(),
                            }
                        )
                        last_mtime = mtime
                        last_status = status
                    else:
                        await ws.send_json({"type": "heartbeat", "ts": utc_now_iso()})
            except WebSocketDisconnect:
                pass

    return application


app = create_app()
