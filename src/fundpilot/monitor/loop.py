"""Single-shot inspection and continuous background monitoring loop."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

from fundpilot.agent.event_agent import EventAgent
from fundpilot.agent.runtime import AgentRuntime
from fundpilot.config import (
    LAST_SNAPSHOT_FILE,
    MONITOR_STATE_FILE,
    load_json,
    load_settings,
    load_watchlist,
    minutes_between,
    save_json,
    setup_logging,
    utc_now_iso,
)
from fundpilot.db.repository import FundPilotRepository
from fundpilot.db.session import DatabaseManager, get_db_manager
from fundpilot.infra.event_bus import create_event_bus
from fundpilot.monitor.notifier import build_notification_text, notify_user
from fundpilot.monitor.poller import poll_once
from fundpilot.rules.trigger_rules import evaluate_triggers

logger = logging.getLogger(__name__)
SEP = "─" * 60


def poll_with_backoff(
    watchlist: list[str],
    *,
    max_attempts: int = 3,
    base_delay_sec: float = 1.5,
) -> dict[str, Any]:
    """Poll market prices with exponential backoff on transient network failures."""
    last_exc: Exception | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            result = poll_once(watchlist)
            if result.get("data") or attempt == max_attempts:
                return result
        except Exception as exc:
            last_exc = exc
            logger.warning("Poll attempt %d/%d failed: %s", attempt, max_attempts, exc)
        if attempt < max_attempts:
            time.sleep(base_delay_sec * (2 ** (attempt - 1)))
    if last_exc is not None:
        raise last_exc
    return {"polled_at": utc_now_iso(), "data": {}}


def persist_monitor_cycle(
    current_poll: dict[str, Any],
    events: list[dict[str, Any]],
    db_manager: DatabaseManager | None = None,
) -> tuple[int, int]:
    """Persist polled market snapshots & alerts to DB and broadcast over EventBus if configured."""

    async def _write() -> tuple[int, int]:
        db = db_manager or get_db_manager()
        await db.init_db()
        repo = FundPilotRepository(db)
        snap_n = await repo.save_poll_snapshot(current_poll)
        alert_n = await repo.save_alert_events(events)
        bus = create_event_bus()
        if bus.backend_name == "redis":
            await bus.cache_snapshot(current_poll)
            await bus.publish("snapshot", current_poll)
            await bus.close()
        if db_manager is None:
            await db.close()
        return snap_n, alert_n

    try:
        return asyncio.run(_write())
    except Exception as exc:
        logger.warning("Failed to persist monitor cycle to DB: %s", exc)
        return 0, 0


def can_call_ai(state: dict[str, Any], current_ts: str, cooldown_minutes: int) -> bool:
    last_call = state.get("last_ai_call_at")
    if not last_call:
        return True
    elapsed = minutes_between(last_call, current_ts)
    return True if elapsed is None else elapsed >= cooldown_minutes


def _has_high_severity_events(trigger_result: dict[str, Any]) -> bool:
    events = trigger_result.get("events") or []
    return any(
        str(ev.get("severity") or "").lower() in {"critical", "warning", "high", "strong"}
        for ev in events
        if isinstance(ev, dict)
    )


def investigate_monitor_events(
    current_poll: dict[str, Any],
    trigger_result: dict[str, Any],
    *,
    watchlist: list[str] | None = None,
    lang: str = "zh",
    runtime: AgentRuntime | None = None,
    event_agent: EventAgent | None = None,
    db_manager: DatabaseManager | None = None,
) -> dict[str, Any]:
    """Proactively dispatch autonomous AgentRuntime investigation on high-severity market events.

    Falls back to single-turn EventAgent for routine low-severity heartbeats or LLM errors.
    """
    events = trigger_result.get("events") or []
    if not _has_high_severity_events(trigger_result):
        agent = event_agent or EventAgent()
        return agent.analyze_monitor_cycle(
            current_poll=current_poll,
            trigger_result=trigger_result,
            lang=lang,
        )

    event_lines = [
        f"- [{ev.get('severity', 'warning')}] {ev.get('ticker') or 'MARKET'}: {ev.get('title', '')} ({ev.get('message', '')})"
        for ev in events[:6]
        if isinstance(ev, dict)
    ]
    if lang == "en":
        prompt = (
            "Proactive Market Anomaly Investigation:\n"
            + "\n".join(event_lines)
            + "\n\nInvestigate the root cause (check live prices, Hybrid RAG news, and portfolio risk "
            "if relevant) and produce a concise grounded alert briefing with citations."
        )
    else:
        prompt = (
            "主动监控异动调查任务：\n"
            + "\n".join(event_lines)
            + "\n\n请自主核查相关标的实时行情、检索 Hybrid RAG 最新新闻证据并评估组合风险影响，"
            "输出一份简洁、带引用编号的异动研报简报。"
        )

    checkpoints: list[dict[str, Any]] = []
    try:
        agent_rt = runtime or AgentRuntime(max_steps=5)
        run_res = agent_rt.run(
            prompt,
            current_poll=current_poll,
            watchlist=watchlist or load_watchlist(),
            lang=lang,
            on_checkpoint=lambda st: checkpoints.append(st.to_checkpoint_dict()),
        )
        if checkpoints:
            _persist_proactive_checkpoints(checkpoints[-1], db_manager=db_manager)

        if run_res.get("status") == "completed" and run_res.get("final_answer"):
            return {
                "mode": "proactive_agent",
                "thread_id": run_res.get("thread_id"),
                "tools_used": run_res.get("tools_used", []),
                "steps": run_res.get("steps", 1),
                "summary": trigger_result.get("market_summary", {}),
                "events": events,
                "ai_text": run_res["final_answer"],
            }
    except Exception as exc:
        logger.warning("Proactive autonomous investigation failed; falling back to EventAgent: %s", exc)

    fallback = event_agent or EventAgent()
    return fallback.analyze_monitor_cycle(
        current_poll=current_poll,
        trigger_result=trigger_result,
        lang=lang,
    )


def _persist_proactive_checkpoints(
    state_dict: dict[str, Any],
    *,
    db_manager: DatabaseManager | None = None,
) -> None:
    async def _save() -> None:
        db = db_manager or get_db_manager()
        await db.init_db()
        repo = FundPilotRepository(db)
        await repo.save_agent_checkpoint(state_dict)
        if db_manager is None:
            await db.close()

    try:
        asyncio.run(_save())
    except Exception as exc:
        logger.warning("Failed to persist proactive agent checkpoint: %s", exc)


def _print_poll_summary(poll: dict[str, Any]) -> None:
    data = poll.get("data", {})
    print(f"\n{SEP}")
    print(f"  行情快照  ({poll.get('polled_at', '?')})  共 {len(data)} 只")
    print(SEP)
    print(f"  {'代码':<10} {'最新价':>10}  {'日涨跌':>8}  {'周涨跌':>8}  {'数据日期':>12}")
    print(SEP)
    for ticker, item in data.items():
        price = item.get("latest_price")
        d_pct = item.get("daily_change_pct")
        w_pct = item.get("week_change_pct")
        date = item.get("data_date", "")
        p_str = f"{price:.4f}" if price is not None else "    --"
        d_str = f"{d_pct:+.2f}%" if d_pct is not None else "    --"
        w_str = f"{w_pct:+.2f}%" if w_pct is not None else "    --"
        print(f"  {ticker:<10} {p_str:>10}  {d_str:>8}  {w_str:>8}  {date:>12}")
    print(SEP)


def _print_trigger_summary(tr: dict[str, Any]) -> None:
    ms = tr.get("market_summary") or {}
    top = ms.get("max_abs_move_ticker")
    top_m = ms.get("max_abs_move_pct")
    top_str = f"  最大波动：{top} {float(top_m):+.2f}%" if top and top_m is not None else ""

    print(f"\n{SEP}")
    print(
        f"  触发规则摘要 — "
        f"上涨 {ms.get('up_count', 0)} / "
        f"下跌 {ms.get('down_count', 0)} / "
        f"持平 {ms.get('flat_count', 0)}"
        f"{top_str}"
    )
    events = tr.get("events") or []
    if events:
        print(f"  触发事件（{len(events)} 个）：")
        for ev in events:
            ticker = ev.get("ticker") or "全局"
            sev = ev.get("severity", "info")
            print(f"    [{sev:6}] {ticker}: {ev.get('title', '')}")
    else:
        print("  无触发事件。")
    print(SEP)


def run_monitor_once(lang: str = "zh") -> dict[str, Any]:
    """Run a single polling, rule evaluation, and AI analysis cycle."""
    setup_logging()
    watchlist = load_watchlist()
    settings = load_settings()
    agent = EventAgent()

    current_poll = poll_once(watchlist)
    last_snapshot = load_json(LAST_SNAPSHOT_FILE, {})
    state = load_json(MONITOR_STATE_FILE, {})
    if not isinstance(state, dict):
        state = {}

    trigger_result = evaluate_triggers(
        current_poll=current_poll,
        last_snapshot=last_snapshot if isinstance(last_snapshot, dict) else None,
        state=state,
        config=settings,
    )
    ai_result = agent.analyze_monitor_cycle(
        current_poll=current_poll,
        trigger_result=trigger_result,
        lang=lang,
    )

    _print_poll_summary(current_poll)
    _print_trigger_summary(trigger_result)
    print(f"\n{SEP}\n  AI 分析\n{SEP}\n{ai_result.get('ai_text', '（无回答）')}\n{SEP}")

    state["last_ai_call_at"] = current_poll["polled_at"]
    if trigger_result.get("inspection_needed"):
        state["last_inspection_at"] = current_poll["polled_at"]

    save_json(MONITOR_STATE_FILE, state)
    save_json(LAST_SNAPSHOT_FILE, current_poll)
    persist_monitor_cycle(current_poll, trigger_result.get("events", []))

    return {
        "snapshot": current_poll,
        "trigger_result": trigger_result,
        "ai_result": ai_result,
    }


def run_monitor_loop(
    stop_event: threading.Event | None = None,
    lang: str = "zh",
) -> None:
    """Continuously poll the watchlist, evaluate triggers, and notify on significant events."""
    setup_logging()
    agent = EventAgent()
    initial_settings = load_settings()
    initial_watchlist = load_watchlist()

    logger.info("Monitor loop started (%d tickers).", len(initial_watchlist))
    logger.info(
        "Settings: interval=%ss | cooldown=%smin | alert=%s%%",
        initial_settings.get("poll_interval_seconds"),
        initial_settings.get("ai_cooldown_minutes"),
        initial_settings.get("daily_move_alert_pct"),
    )

    while not (stop_event and stop_event.is_set()):
        settings = load_settings()
        watchlist = load_watchlist()
        logger.info("Polling cycle started at %s", utc_now_iso())

        try:
            current_poll = poll_with_backoff(watchlist)
            last_snapshot = load_json(LAST_SNAPSHOT_FILE, {})
            state = load_json(MONITOR_STATE_FILE, {})
            if not isinstance(state, dict):
                state = {}

            trigger_result = evaluate_triggers(
                current_poll=current_poll,
                last_snapshot=last_snapshot if isinstance(last_snapshot, dict) else None,
                state=state,
                config=settings,
            )

            should_run_ai = bool(trigger_result.get("should_run_ai"))
            ai_allowed = can_call_ai(
                state=state,
                current_ts=current_poll["polled_at"],
                cooldown_minutes=int(settings["ai_cooldown_minutes"]),
            )

            ms = trigger_result.get("market_summary") or {}
            logger.info(
                "Market summary: up=%d down=%d flat=%d | events=%d | ai=%s | cooldown_ok=%s",
                ms.get("up_count", 0),
                ms.get("down_count", 0),
                ms.get("flat_count", 0),
                len(trigger_result.get("events", [])),
                should_run_ai,
                ai_allowed,
            )

            if should_run_ai and ai_allowed:
                ai_result = investigate_monitor_events(
                    current_poll=current_poll,
                    trigger_result=trigger_result,
                    watchlist=watchlist,
                    lang=lang,
                    event_agent=agent,
                )
                notify_user("FundPilot 监控提醒", build_notification_text(ai_result))

                state["last_ai_call_at"] = current_poll["polled_at"]
                if trigger_result.get("inspection_needed"):
                    state["last_inspection_at"] = current_poll["polled_at"]
                save_json(MONITOR_STATE_FILE, state)
            else:
                logger.info("AI skipped this cycle.")

            save_json(LAST_SNAPSHOT_FILE, current_poll)
            persist_monitor_cycle(current_poll, trigger_result.get("events", []))

        except KeyboardInterrupt:
            logger.info("Monitor loop stopped by user.")
            break
        except Exception:
            logger.exception("Monitor cycle error")

        interval = max(5, int(settings.get("poll_interval_seconds", 300)))
        if stop_event is not None:
            if stop_event.wait(interval):
                break
        else:
            try:
                time.sleep(interval)
            except KeyboardInterrupt:
                logger.info("Monitor loop stopped by user.")
                break


def main() -> None:
    run_monitor_loop()
