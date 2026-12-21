"""FundPilot FastAPI backend — REST API + smart WebSocket push + static frontend."""

from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from fundpilot import __version__
from fundpilot.agent.event_agent import EventAgent
from fundpilot.agent.orchestrator import Orchestrator
from fundpilot.analytics.chart import plot_kline
from fundpilot.api.process_manager import MonitorProcessManager
from fundpilot.api.schemas import AskRequest, ChartRequest, InspectRequest, RecommendRequest
from fundpilot.config import (
    FRONTEND_DIR,
    LAST_SNAPSHOT_FILE,
    MONITOR_STATE_FILE,
    load_json,
    load_settings,
    load_watchlist,
    utc_now_iso,
)
from fundpilot.data.price_provider import fetch_ohlcv_bars
from fundpilot.llm.client import ask_llm
from fundpilot.llm.prompts import build_recommend_prompt, get_recommend_system
from fundpilot.ml.router import Router
from fundpilot.monitor.poller import get_fresh_or_poll, poll_once
from fundpilot.rules.recommendation_rules import evaluate_all
from fundpilot.rules.trigger_rules import evaluate_triggers

logger = logging.getLogger(__name__)


def _snapshot_mtime() -> float | None:
    try:
        return LAST_SNAPSHOT_FILE.stat().st_mtime if LAST_SNAPSHOT_FILE.exists() else None
    except OSError:
        return None


def create_app(process_manager: MonitorProcessManager | None = None) -> FastAPI:
    """Create and configure the FundPilot FastAPI application."""
    manager = process_manager or MonitorProcessManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        manager.shutdown()

    application = FastAPI(
        title="FundPilot API",
        version=__version__,
        docs_url="/api/docs",
        lifespan=lifespan,
    )
    application.state.monitor_manager = manager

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
        return {"status": "ok", "version": __version__, "ts": utc_now_iso()}

    # ── Watchlist, settings, snapshot, alerts ─────────────────────────────────

    @application.get("/api/watchlist")
    async def get_watchlist():
        return {"tickers": load_watchlist()}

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

    # ── AI Actions ────────────────────────────────────────────────────────────

    @application.post("/api/ask")
    async def ask_ai(req: AskRequest):
        question = req.question.strip()
        if not question:
            raise HTTPException(400, "question cannot be empty")
        try:
            watchlist = load_watchlist()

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
                        "attempts": result.get("attempts", 1),
                        "critic_passed": result.get("critic_passed", False),
                        "snapshot": poll,
                    }

                route = Router(watchlist).route(question, poll)
                result = EventAgent().answer_user_question(
                    user_question=question,
                    current_poll=poll,
                    extra_context=route.get("extra_context"),
                    lang=req.lang,
                )
                return {
                    "mode": "fast",
                    "intent": route.get("intent", "ask"),
                    "ai_text": result.get("ai_text") or "（无回答）",
                    "snapshot": poll,
                }

            return await asyncio.to_thread(_run)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("/api/ask failed")
            raise HTTPException(500, str(exc)) from exc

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

            return await asyncio.to_thread(_run)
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

    # ── Smart WebSocket Push ──────────────────────────────────────────────────

    @application.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        last_mtime: float | None = -1.0
        last_status: dict[str, Any] | None = None

        try:
            while True:
                mtime = _snapshot_mtime()
                status = manager.status()

                if mtime != last_mtime or status != last_status:
                    snapshot = load_json(LAST_SNAPSHOT_FILE, {})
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

                await asyncio.sleep(3)
        except WebSocketDisconnect:
            pass

    return application


app = create_app()
