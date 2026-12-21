"""Event trigger rules: daily moves, reversals, stale data, and heartbeat inspection."""

from __future__ import annotations

from typing import Any

from fundpilot.config import DEFAULT_SETTINGS, minutes_between
from fundpilot.schemas import AlertEvent, TriggerResult

DEFAULT_RULE_CONFIG: dict[str, Any] = {
    "daily_move_alert_pct": DEFAULT_SETTINGS["daily_move_alert_pct"],
    "daily_move_strong_pct": DEFAULT_SETTINGS["daily_move_strong_pct"],
    "heartbeat_minutes": DEFAULT_SETTINGS["heartbeat_minutes"],
    "stale_data_minutes": DEFAULT_SETTINGS["stale_data_minutes"],
    "reversal_pct": DEFAULT_SETTINGS["reversal_pct"],
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


def _build_event(
    event_type: str,
    severity: str,
    ticker: str | None,
    title: str,
    message: str,
    extra: dict[str, Any] | None = None,
) -> AlertEvent:
    return {
        "event_type": event_type,
        "severity": severity,
        "ticker": ticker,
        "title": title,
        "message": message,
        "extra": extra or {},
    }


def evaluate_triggers(
    current_poll: dict[str, Any],
    last_snapshot: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> TriggerResult:
    """Evaluate market poll data against alert rules using timezone-safe UTC timestamps."""
    cfg = dict(DEFAULT_RULE_CONFIG)
    if config:
        cfg.update(config)

    state = state or {}
    current_data = (current_poll or {}).get("data", {}) or {}
    current_polled_at = (current_poll or {}).get("polled_at")
    last_data = ((last_snapshot or {}).get("data", {}) if last_snapshot else {}) or {}

    events: list[AlertEvent] = []
    up_count = 0
    down_count = 0
    flat_count = 0
    max_abs_move = 0.0
    max_move_ticker: str | None = None

    for ticker, item in current_data.items():
        if not isinstance(item, dict):
            continue

        daily_change_pct = _safe_float(item.get("daily_change_pct"))
        previous_close = item.get("previous_close")
        latest_price = item.get("latest_price")
        item_ts = item.get("timestamp") or current_polled_at

        if daily_change_pct > 0.05:
            up_count += 1
        elif daily_change_pct < -0.05:
            down_count += 1
        else:
            flat_count += 1

        if abs(daily_change_pct) > abs(max_abs_move):
            max_abs_move = daily_change_pct
            max_move_ticker = ticker

        # 1) Daily move threshold events
        if abs(daily_change_pct) >= cfg["daily_move_strong_pct"]:
            events.append(
                _build_event(
                    "daily_move",
                    "high",
                    ticker,
                    f"{ticker} strong move",
                    (
                        f"{ticker} moved {daily_change_pct:+.2f}% today. "
                        f"latest={latest_price}, prev_close={previous_close}"
                    ),
                    {"daily_change_pct": daily_change_pct, "latest_price": latest_price},
                )
            )
        elif abs(daily_change_pct) >= cfg["daily_move_alert_pct"]:
            events.append(
                _build_event(
                    "daily_move",
                    "medium",
                    ticker,
                    f"{ticker} notable move",
                    (
                        f"{ticker} moved {daily_change_pct:+.2f}% today. "
                        f"latest={latest_price}, prev_close={previous_close}"
                    ),
                    {"daily_change_pct": daily_change_pct, "latest_price": latest_price},
                )
            )

        # 2) Intraday direction reversal against previous snapshot
        prev_item = last_data.get(ticker, {}) if isinstance(last_data, dict) else {}
        prev_change_pct = _safe_float(prev_item.get("daily_change_pct"), default=0.0)
        prev_price = prev_item.get("latest_price")

        if (
            abs(prev_change_pct) >= cfg["reversal_pct"]
            and abs(daily_change_pct) >= cfg["reversal_pct"]
            and (prev_change_pct * daily_change_pct < 0)
        ):
            events.append(
                _build_event(
                    "reversal",
                    "high",
                    ticker,
                    f"{ticker} reversal detected",
                    (
                        f"{ticker} daily move changed direction from "
                        f"{prev_change_pct:+.2f}% to {daily_change_pct:+.2f}%."
                    ),
                    {
                        "previous_daily_change_pct": prev_change_pct,
                        "current_daily_change_pct": daily_change_pct,
                        "previous_price": prev_price,
                        "current_price": latest_price,
                    },
                )
            )

        # 3) Stale data check (timezone-safe UTC difference)
        gap_minutes = minutes_between(item_ts, current_polled_at)
        if gap_minutes is not None and gap_minutes >= cfg["stale_data_minutes"]:
            events.append(
                _build_event(
                    "stale_data",
                    "medium",
                    ticker,
                    f"{ticker} data may be stale",
                    f"{ticker} timestamp appears {gap_minutes:.1f} minutes older than current poll time.",
                    {"gap_minutes": round(gap_minutes, 2), "item_timestamp": item_ts},
                )
            )

    # 4) Scheduled heartbeat inspection
    inspection_needed = False
    last_inspection_at = state.get("last_inspection_at")
    since_inspection = minutes_between(last_inspection_at, current_polled_at)

    if last_inspection_at is None or (
        since_inspection is not None and since_inspection >= cfg["heartbeat_minutes"]
    ):
        inspection_needed = True

    if inspection_needed:
        events.append(
            _build_event(
                "heartbeat_inspection",
                "low",
                None,
                "Scheduled inspection",
                "Regular market inspection cycle triggered.",
                {
                    "heartbeat_minutes": cfg["heartbeat_minutes"],
                    "last_inspection_at": last_inspection_at,
                },
            )
        )

    return {
        "should_run_ai": bool(events),
        "events": events,
        "inspection_needed": inspection_needed,
        "market_summary": {
            "polled_at": current_polled_at,
            "watchlist_size": len(current_data),
            "up_count": up_count,
            "down_count": down_count,
            "flat_count": flat_count,
            "max_abs_move_ticker": max_move_ticker,
            "max_abs_move_pct": round(max_abs_move, 4),
        },
    }
