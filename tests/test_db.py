"""Tests for async SQLAlchemy persistence and observability metrics repository."""

from __future__ import annotations

import asyncio

from fundpilot.db.repository import FundPilotRepository
from fundpilot.db.session import DatabaseManager


def _run(coro):
    return asyncio.run(coro)


def test_save_and_query_snapshots_and_alerts():
    async def _scenario():
        db = DatabaseManager("sqlite+aiosqlite:///:memory:")
        await db.init_db()
        repo = FundPilotRepository(db)

        poll = {
            "polled_at": "2026-06-01T10:00:00+00:00",
            "data": {
                "VUAG": {
                    "symbol": "VUAG.L",
                    "asset_type": "uk_asset",
                    "latest_price": 92.5,
                    "previous_close": 91.0,
                    "daily_change_pct": 1.65,
                    "volume": 12000,
                },
                "AAPL": {
                    "symbol": "AAPL",
                    "asset_type": "us_asset",
                    "latest_price": 210.0,
                    "previous_close": 208.0,
                    "daily_change_pct": 0.96,
                    "volume": 500000,
                },
            },
        }
        inserted = await repo.save_poll_snapshot(poll)
        assert inserted == 2

        history = await repo.get_price_history("vuag", limit=10)
        assert len(history) == 1
        assert history[0]["ticker"] == "VUAG"
        assert history[0]["latest_price"] == 92.5

        saved_alerts = await repo.save_alert_events(
            [
                {
                    "event_type": "daily_move",
                    "severity": "medium",
                    "ticker": "VUAG",
                    "title": "VUAG notable move",
                    "message": "VUAG moved +1.65%",
                    "extra": {"daily_change_pct": 1.65},
                }
            ]
        )
        assert saved_alerts == 1

        recent = await repo.list_recent_alerts(limit=10)
        assert len(recent) == 1
        assert recent[0]["ticker"] == "VUAG"
        assert recent[0]["extra"]["daily_change_pct"] == 1.65

        await db.close()

    _run(_scenario())


def test_agent_runs_and_observability_metrics():
    async def _scenario():
        db = DatabaseManager("sqlite+aiosqlite:///:memory:")
        await db.init_db()
        repo = FundPilotRepository(db)

        await repo.record_agent_run(
            mode="fast",
            lang="zh",
            question="VUAG和CSP1重叠吗？",
            final_answer="高度重叠",
            latency_ms=120,
            intent="overlap",
        )
        await repo.record_agent_run(
            mode="agent",
            lang="en",
            question="Analyze portfolio",
            final_answer="Summary",
            latency_ms=800,
            plan=["[0] portfolio: analyze", "[1] synthesize: combine"],
            attempts=1,
            critic_passed=True,
        )
        await repo.record_agent_run(
            mode="agent",
            lang="en",
            question="Check moves",
            final_answer="Revised",
            latency_ms=1400,
            plan=["[0] poll: fetch", "[1] synthesize: combine"],
            attempts=2,
            critic_passed=False,
        )

        runs = await repo.list_agent_runs(limit=10)
        assert len(runs) == 3

        metrics = await repo.get_observability_metrics()
        assert metrics["total_runs"] == 3
        assert metrics["p50_latency_ms"] == 800
        assert metrics["p95_latency_ms"] == 1400
        assert metrics["critic_runs"] == 2
        assert metrics["critic_pass_rate"] == 0.5
        assert metrics["avg_attempts"] == 1.5
        assert metrics["by_mode"] == {"fast": 1, "agent": 2}
        assert metrics["by_intent"] == {"overlap": 1}

        await db.close()

    _run(_scenario())
