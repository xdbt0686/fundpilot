"""Tests for fundpilot.rules.trigger_rules — alerts, reversals, stale data, and heartbeat."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fundpilot.rules.trigger_rules import evaluate_triggers

DEFAULT_CONFIG = {
    "daily_move_alert_pct": 1.5,
    "daily_move_strong_pct": 3.0,
    "stale_data_minutes": 20,
    "reversal_pct": 1.0,
    "heartbeat_minutes": 30,
}


def _make_poll(ticker: str, daily_change_pct: float = 0.0, timestamp: str | None = None):
    now = datetime.now(timezone.utc)
    ts = timestamp or now.isoformat(timespec="seconds")
    return {
        "polled_at": now.isoformat(timespec="seconds"),
        "data": {
            ticker: {
                "ticker": ticker,
                "latest_price": 100.0,
                "previous_close": 100.0,
                "daily_change_pct": daily_change_pct,
                "timestamp": ts,
                "asset_type": "uk_asset",
            }
        },
    }


class TestEvaluateTriggers:
    def test_no_price_alert_flat_market(self):
        poll = _make_poll("VUAG", daily_change_pct=0.1)
        result = evaluate_triggers(poll, None, {}, DEFAULT_CONFIG)
        price_events = [
            e for e in result["events"] if e.get("event_type") != "heartbeat_inspection"
        ]
        assert len(price_events) == 0

    def test_large_move_triggers_medium_event(self):
        poll = _make_poll("VUAG", daily_change_pct=2.5)
        result = evaluate_triggers(poll, None, {}, DEFAULT_CONFIG)
        moves = [e for e in result["events"] if e["event_type"] == "daily_move"]
        assert len(moves) == 1
        assert moves[0]["severity"] == "medium"

    def test_strong_move_triggers_high_severity(self):
        poll = _make_poll("VUAG", daily_change_pct=-4.0)
        result = evaluate_triggers(poll, None, {}, DEFAULT_CONFIG)
        moves = [e for e in result["events"] if e["event_type"] == "daily_move"]
        assert len(moves) == 1
        assert moves[0]["severity"] == "high"

    def test_reversal_triggers_high_event(self):
        prev = _make_poll("VUAG", daily_change_pct=1.8)
        curr = _make_poll("VUAG", daily_change_pct=-1.4)
        result = evaluate_triggers(curr, prev, {"last_inspection_at": curr["polled_at"]}, DEFAULT_CONFIG)
        reversals = [e for e in result["events"] if e["event_type"] == "reversal"]
        assert len(reversals) == 1
        assert reversals[0]["severity"] == "high"

    def test_stale_data_triggers_even_with_naive_item_timestamp(self):
        old_naive_ts = (datetime.now(timezone.utc) - timedelta(minutes=30)).replace(tzinfo=None).isoformat(timespec="seconds")
        poll = _make_poll("VUAG", daily_change_pct=0.0, timestamp=old_naive_ts)
        result = evaluate_triggers(poll, None, {"last_inspection_at": poll["polled_at"]}, DEFAULT_CONFIG)
        stale = [e for e in result["events"] if e["event_type"] == "stale_data"]
        assert len(stale) == 1

    def test_empty_poll_no_crash(self):
        poll = {"polled_at": datetime.now(timezone.utc).isoformat(), "data": {}}
        result = evaluate_triggers(poll, None, {}, DEFAULT_CONFIG)
        assert "events" in result
        assert result["market_summary"]["watchlist_size"] == 0
