"""High-level async repository for persisting snapshots, alerts, and agent telemetry."""

from __future__ import annotations

import json
import math
from typing import Any

from sqlalchemy import delete, desc, func, select

from fundpilot.config import parse_iso_utc, utc_now
from fundpilot.db.models import (
    AgentRun,
    AlertRecord,
    FocusTicker,
    PriceSnapshot,
    RagDocumentRecord,
)
from fundpilot.db.session import DatabaseManager, get_db_manager


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(len(sorted_vals) * pct) - 1))
    return sorted_vals[idx]


class FundPilotRepository:
    """Async data-access repository decoupled from FastAPI routes and agent logic."""

    def __init__(self, db: DatabaseManager | None = None) -> None:
        self.db = db or get_db_manager()

    # ── Market Snapshots ──────────────────────────────────────────────────────

    async def save_poll_snapshot(self, poll: dict[str, Any]) -> int:
        data = (poll or {}).get("data") or {}
        if not isinstance(data, dict) or not data:
            return 0
        polled_dt = parse_iso_utc(poll.get("polled_at")) or utc_now()

        rows = [
            PriceSnapshot(
                polled_at=polled_dt,
                ticker=str(ticker).upper(),
                symbol=str(item.get("symbol") or ""),
                asset_type=str(item.get("asset_type") or "unknown"),
                latest_price=item.get("latest_price"),
                previous_close=item.get("previous_close"),
                daily_change_pct=item.get("daily_change_pct"),
                week_change_pct=item.get("week_change_pct"),
                month_change_pct=item.get("month_change_pct"),
                vs_ma20_pct=item.get("vs_ma20_pct"),
                volume=item.get("volume"),
                volume_ratio=item.get("volume_ratio"),
            )
            for ticker, item in data.items()
            if isinstance(item, dict)
        ]
        if not rows:
            return 0

        async with self.db.session() as sess:
            sess.add_all(rows)
        return len(rows)

    async def get_price_history(self, ticker: str, limit: int = 100) -> list[dict[str, Any]]:
        norm = ticker.upper().strip()
        async with self.db.session() as sess:
            stmt = (
                select(PriceSnapshot)
                .where(PriceSnapshot.ticker == norm)
                .order_by(desc(PriceSnapshot.polled_at))
                .limit(limit)
            )
            rows = (await sess.execute(stmt)).scalars().all()
        return [
            {
                "polled_at": r.polled_at.isoformat() if r.polled_at else None,
                "ticker": r.ticker,
                "symbol": r.symbol,
                "latest_price": r.latest_price,
                "daily_change_pct": r.daily_change_pct,
                "volume": r.volume,
            }
            for r in reversed(rows)
        ]

    # ── Alert Events ──────────────────────────────────────────────────────────

    async def save_alert_events(self, events: list[dict[str, Any]]) -> int:
        if not events:
            return 0
        now = utc_now()
        rows = [
            AlertRecord(
                created_at=now,
                event_type=str(ev.get("event_type") or "unknown"),
                severity=str(ev.get("severity") or "info"),
                ticker=ev.get("ticker"),
                title=str(ev.get("title") or ""),
                message=str(ev.get("message") or ""),
                extra_json=json.dumps(ev.get("extra") or {}, ensure_ascii=False),
            )
            for ev in events
            if isinstance(ev, dict)
        ]
        async with self.db.session() as sess:
            sess.add_all(rows)
        return len(rows)

    async def list_recent_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        async with self.db.session() as sess:
            stmt = select(AlertRecord).order_by(desc(AlertRecord.created_at)).limit(limit)
            rows = (await sess.execute(stmt)).scalars().all()
        return [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "event_type": r.event_type,
                "severity": r.severity,
                "ticker": r.ticker,
                "title": r.title,
                "message": r.message,
                "extra": json.loads(r.extra_json or "{}"),
            }
            for r in rows
        ]

    # ── Agent Runs & Observability Metrics ────────────────────────────────────

    async def record_agent_run(
        self,
        *,
        mode: str,
        lang: str,
        question: str,
        final_answer: str,
        latency_ms: int,
        intent: str | None = None,
        plan: list[str] | None = None,
        attempts: int = 1,
        critic_passed: bool | None = None,
        error: str | None = None,
    ) -> int:
        row = AgentRun(
            created_at=utc_now(),
            mode=mode,
            lang=lang,
            question=question,
            intent=intent,
            plan_json=json.dumps(plan or [], ensure_ascii=False),
            final_answer=final_answer,
            attempts=attempts,
            critic_passed=critic_passed,
            latency_ms=max(0, int(latency_ms)),
            error=error,
        )
        async with self.db.session() as sess:
            sess.add(row)
            await sess.flush()
            return row.id

    async def list_agent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        async with self.db.session() as sess:
            stmt = select(AgentRun).order_by(desc(AgentRun.created_at)).limit(limit)
            rows = (await sess.execute(stmt)).scalars().all()
        return [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "mode": r.mode,
                "lang": r.lang,
                "question": r.question,
                "intent": r.intent,
                "plan": json.loads(r.plan_json or "[]"),
                "final_answer": r.final_answer,
                "attempts": r.attempts,
                "critic_passed": r.critic_passed,
                "latency_ms": r.latency_ms,
                "error": r.error,
            }
            for r in rows
        ]

    async def get_observability_metrics(self) -> dict[str, Any]:
        """Compute aggregate latency percentiles, critic pass rate, and intent breakdown."""
        async with self.db.session() as sess:
            runs = (await sess.execute(select(AgentRun))).scalars().all()
            snapshot_count = (
                await sess.execute(select(func.count(PriceSnapshot.id)))
            ).scalar_one()
            alert_count = (await sess.execute(select(func.count(AlertRecord.id)))).scalar_one()

        total_runs = len(runs)
        latencies = sorted(r.latency_ms for r in runs if r.latency_ms is not None)
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

        critic_runs = [r for r in runs if r.critic_passed is not None]
        critic_pass_rate = (
            round(sum(1 for r in critic_runs if r.critic_passed) / len(critic_runs), 4)
            if critic_runs
            else None
        )
        avg_attempts = (
            round(sum(r.attempts for r in critic_runs) / len(critic_runs), 2)
            if critic_runs
            else None
        )

        by_mode: dict[str, int] = {}
        by_intent: dict[str, int] = {}
        for r in runs:
            by_mode[r.mode] = by_mode.get(r.mode, 0) + 1
            if r.intent:
                by_intent[r.intent] = by_intent.get(r.intent, 0) + 1

        return {
            "total_runs": total_runs,
            "avg_latency_ms": avg_latency,
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "critic_runs": len(critic_runs),
            "critic_pass_rate": critic_pass_rate,
            "avg_attempts": avg_attempts,
            "by_mode": by_mode,
            "by_intent": by_intent,
            "persisted_snapshots": int(snapshot_count),
            "persisted_alerts": int(alert_count),
        }

    # ── RAG Documents ─────────────────────────────────────────────────────────

    async def upsert_rag_documents(self, docs: list[dict[str, Any]]) -> int:
        """Idempotently persist source documents deduplicated by doc_id."""
        if not docs:
            return 0
        incoming_ids = [str(d["doc_id"]) for d in docs if d.get("doc_id")]
        if not incoming_ids:
            return 0

        async with self.db.session() as sess:
            existing_rows = (
                await sess.execute(
                    select(RagDocumentRecord.doc_id).where(RagDocumentRecord.doc_id.in_(incoming_ids))
                )
            ).scalars().all()
            existing = set(existing_rows)

            to_insert = []
            for d in docs:
                doc_id = str(d.get("doc_id") or "")
                if not doc_id or doc_id in existing:
                    continue
                existing.add(doc_id)
                to_insert.append(
                    RagDocumentRecord(
                        doc_id=doc_id,
                        ticker=d.get("ticker"),
                        title=str(d.get("title") or "")[:300],
                        source=str(d.get("source") or "")[:120],
                        url=str(d.get("url") or ""),
                        published_at=parse_iso_utc(d.get("published_at")),
                        content=str(d.get("content") or ""),
                        created_at=utc_now(),
                    )
                )
            if to_insert:
                sess.add_all(to_insert)
            return len(to_insert)

    async def list_rag_documents(
        self,
        ticker: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        async with self.db.session() as sess:
            stmt = select(RagDocumentRecord).order_by(desc(RagDocumentRecord.created_at)).limit(limit)
            if ticker:
                stmt = stmt.where(RagDocumentRecord.ticker == ticker.upper().strip())
            rows = (await sess.execute(stmt)).scalars().all()
        return [
            {
                "doc_id": r.doc_id,
                "ticker": r.ticker,
                "title": r.title,
                "source": r.source,
                "url": r.url,
                "published_at": r.published_at.isoformat() if r.published_at else None,
                "content": r.content,
            }
            for r in rows
        ]

    # ── Focus / Starred Tickers ───────────────────────────────────────────────

    async def list_focus_tickers(self) -> list[str]:
        async with self.db.session() as sess:
            stmt = select(FocusTicker.ticker).order_by(FocusTicker.created_at)
            rows = (await sess.execute(stmt)).scalars().all()
        return [str(t).upper() for t in rows]

    async def toggle_focus_ticker(self, ticker: str, focused: bool | None = None) -> tuple[bool, list[str]]:
        """Toggle (or explicitly set) focus status for a ticker; returns (is_focused, all_focused)."""
        norm = ticker.upper().strip()
        if not norm:
            return False, await self.list_focus_tickers()

        async with self.db.session() as sess:
            existing = (
                await sess.execute(select(FocusTicker).where(FocusTicker.ticker == norm))
            ).scalar_one_or_none()

            should_focus = (existing is None) if focused is None else focused
            if should_focus and existing is None:
                sess.add(FocusTicker(ticker=norm, created_at=utc_now()))
            elif not should_focus and existing is not None:
                await sess.delete(existing)

        return should_focus, await self.list_focus_tickers()

    async def set_focus_tickers(self, tickers: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
        async with self.db.session() as sess:
            await sess.execute(delete(FocusTicker))
            now = utc_now()
            if cleaned:
                sess.add_all([FocusTicker(ticker=t, created_at=now) for t in cleaned])
        return cleaned
