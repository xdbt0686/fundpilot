"""Integration tests for FundPilot FastAPI endpoints."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager


def _make_test_app():
    return create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))


def test_health_and_static_assets():
    with TestClient(_make_test_app()) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        index = client.get("/")
        assert index.status_code == 200
        assert "/static/app.js" in index.text

        js = client.get("/static/app.js")
        assert js.status_code == 200
        css = client.get("/static/styles.css")
        assert css.status_code == 200


def test_watchlist_and_settings():
    with TestClient(_make_test_app()) as client:
        wl = client.get("/api/watchlist")
        assert wl.status_code == 200
        assert "VUAG" in wl.json()["tickers"]

        settings = client.get("/api/settings")
        assert settings.status_code == 200
        assert settings.json()["poll_interval_seconds"] >= 5


def test_focus_tickers_crud_and_toggle():
    with TestClient(_make_test_app()) as client:
        assert client.get("/api/focus").json()["tickers"] == []

        r1 = client.post("/api/focus/vuag/toggle")
        assert r1.status_code == 200
        assert r1.json() == {"ticker": "VUAG", "focused": True, "tickers": ["VUAG"]}

        r2 = client.post("/api/focus/nvda/toggle")
        assert r2.json()["tickers"] == ["VUAG", "NVDA"]

        r3 = client.post("/api/focus/VUAG/toggle")
        assert r3.json() == {"ticker": "VUAG", "focused": False, "tickers": ["NVDA"]}

        r4 = client.put("/api/focus", json={"tickers": ["aapl", "VUAG", "aapl"]})
        assert r4.status_code == 200
        assert r4.json()["tickers"] == ["AAPL", "VUAG"]
        assert client.get("/api/focus").json()["tickers"] == ["AAPL", "VUAG"]


def test_history_uses_symbol_resolution():
    mock_bars = [
        {"time": "2026-01-02", "open": 90.0, "high": 91.0, "low": 89.5, "close": 90.8, "volume": 1000}
    ]
    with (
        patch("fundpilot.api.server.fetch_ohlcv_bars", return_value=("VUAG.L", mock_bars)) as mock_fn,
        TestClient(_make_test_app()) as client,
    ):
        resp = client.get("/api/history/vuag?period=1mo")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ticker"] == "VUAG"
        assert body["symbol"] == "VUAG.L"
        assert body["bars"] == mock_bars
        mock_fn.assert_called_once_with("VUAG", "1mo")


def test_ask_fast_mode_uses_router_and_returns_intent():
    fake_poll = {"polled_at": "2026-01-01T10:00:00+00:00", "data": {"VUAG": {"daily_change_pct": 1.0}}}

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        patch(
            "fundpilot.agent.event_agent.EventAgent.answer_user_question",
            return_value={"ai_text": "mocked"},
        ),
        TestClient(_make_test_app()) as client,
    ):
        resp = client.post("/api/ask", json={"question": "VUAG和CSP1重叠吗？", "lang": "zh", "mode": "fast"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "fast"
        assert body["intent"] == "overlap"
        assert body["ai_text"] == "mocked"
        assert "latency_ms" in body

        metrics = client.get("/api/metrics").json()
        assert metrics["total_runs"] == 1


def test_ask_agent_mode_runs_orchestrator():
    fake_poll = {"polled_at": "2026-01-01T10:00:00+00:00", "data": {"VUAG": {"daily_change_pct": 1.0}}}
    fake_orch = {
        "final_answer": "agent answer",
        "plan": ["[0] poll: fetch", "[1] synthesize: answer"],
        "dag_layers": [[0], [1]],
        "attempts": 1,
        "critic_passed": True,
    }

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        patch("fundpilot.agent.orchestrator.Orchestrator.run", return_value=fake_orch),
        TestClient(_make_test_app()) as client,
    ):
        resp = client.post("/api/ask", json={"question": "Analyze VUAG", "lang": "en", "mode": "agent"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "agent"
        assert body["critic_passed"] is True
        assert body["ai_text"] == "agent answer"
