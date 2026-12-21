"""Tests for M4 infrastructure (EventBus, exponential backoff) and Agent evaluation suite."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from fastapi.testclient import TestClient

from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager
from fundpilot.infra.event_bus import InMemoryEventBus, create_event_bus
from fundpilot.monitor.loop import poll_with_backoff


def test_in_memory_event_bus_publish_subscribe_and_cache():
    async def _scenario():
        bus = InMemoryEventBus()
        assert await bus.get_cached_snapshot() is None

        snap = {"polled_at": "2026-06-01T12:00:00+00:00", "data": {"VUAG": {"latest_price": 91.2}}}
        await bus.cache_snapshot(snap, ttl_seconds=60)
        assert (await bus.get_cached_snapshot()) == snap

        async with bus.subscribe() as queue:
            await bus.publish("snapshot", snap)
            received = await asyncio.wait_for(queue.get(), timeout=1.0)
            assert received["type"] == "snapshot"
            assert received["payload"] == snap

        await bus.close()

    asyncio.run(_scenario())


def test_create_event_bus_defaults_to_memory():
    bus = create_event_bus(redis_url=None)
    assert bus.backend_name == "memory"


def test_poll_with_backoff_retries_transient_failures():
    attempts = {"n": 0}

    def flaky_poll(_watchlist):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient network error")
        return {"polled_at": "2026-06-01T12:00:00+00:00", "data": {"VUAG": {"latest_price": 90.0}}}

    with patch("fundpilot.monitor.loop.poll_once", side_effect=flaky_poll):
        res = poll_with_backoff(["VUAG"], max_attempts=3, base_delay_sec=0.01)
    assert attempts["n"] == 3
    assert "VUAG" in res["data"]


def test_health_reports_event_bus_and_refresh_publishes():
    bus = InMemoryEventBus()
    app = create_app(
        db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"),
        event_bus=bus,
    )
    fake_poll = {"polled_at": "2026-06-01T12:00:00+00:00", "data": {"VUAG": {"latest_price": 95.5}}}

    with (
        patch("fundpilot.api.server.poll_once", return_value=fake_poll),
        TestClient(app) as client,
    ):
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["event_bus"] == "memory"

        resp = client.post("/api/refresh")
        assert resp.status_code == 200
        cached = asyncio.run(bus.get_cached_snapshot())
        assert cached == fake_poll


def test_agent_eval_suite_achieves_100_percent_interception():
    from evals.agent_eval import run_agent_eval

    res = run_agent_eval()
    h = res["hallucination_ablation"]
    d = res["dag_concurrency"]
    assert h["total_cases"] == 20
    assert h["single_turn_error_rate"] == 1.0
    assert h["three_layer_error_rate"] == 0.0
    assert h["direction_interception_rate"] == 1.0
    assert h["citation_interception_rate"] == 1.0
    assert d["speedup"] >= 2.0
