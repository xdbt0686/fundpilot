"""Console and optional Windows desktop toast notifications."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def notify_console(title: str, message: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}\n{message}\n{'=' * 60}\n")


def notify_user(title: str, message: str, duration: int = 10) -> None:
    """Attempt Windows toast notification when available; always fall back cleanly to console."""
    try:
        from win10toast import ToastNotifier

        toaster = ToastNotifier()
        toaster.show_toast(title=title, msg=message, duration=duration, threaded=True)
        return
    except ImportError:
        logger.debug("win10toast not installed; using console notifier")
    except Exception as exc:
        logger.warning("Windows toast notification failed: %s", exc)

    notify_console(title, message)


def build_notification_text(ai_result: dict[str, Any]) -> str:
    events = ai_result.get("events", []) or []
    summary = ai_result.get("summary", {}) or {}
    lines = []

    if summary:
        lines.append(
            f"概况：上涨 {summary.get('up_count', 0)} / "
            f"下跌 {summary.get('down_count', 0)} / "
            f"平 {summary.get('flat_count', 0)}"
        )
        ticker = summary.get("max_abs_move_ticker")
        move = summary.get("max_abs_move_pct")
        if ticker is not None and move is not None:
            lines.append(f"最大波动：{ticker} {float(move):+.2f}%")

    if events:
        lines.append("事件：")
        for ev in events[:3]:
            ticker = ev.get("ticker") or "WATCHLIST"
            lines.append(f"- [{ev.get('severity', 'info')}] {ticker}: {ev.get('title')}")

    ai_text = (ai_result.get("ai_text") or "").strip()
    if ai_text:
        lines.extend(["", ai_text[:1200]])

    return "\n".join(lines).strip()
