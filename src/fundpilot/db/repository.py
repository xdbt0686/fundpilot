"""High-level async repository for persisting snapshots, alerts, and agent telemetry."""

from __future__ import annotations

import json
import math
from typing import Any

from sqlalchemy import delete, desc, func, select

from fundpilot.config import parse_iso_utc, utc_now
from fundpilot.db.models import (
    AgentCheckpoint,
    AgentMemoryRecord,
    AgentRun,
    AgentSpanRecord,
    AgentThread,
    AlertRecord,
    BrokerAccountSnapshot,
    BrokerHolding,
    FocusTicker,
    PriceSnapshot,
    RagDocumentRecord,
    RebalancePlanRecord,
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

    # ── External Broker Portfolio (Trading 212 Read-Only Sync) ────────────────

    async def save_broker_sync(
        self,
        *,
        broker: str,
        account: dict[str, Any],
        positions: list[dict[str, Any]],
    ) -> int:
        now = utc_now()
        async with self.db.session() as sess:
            sess.add(
                BrokerAccountSnapshot(
                    broker=broker,
                    env=str(account.get("env") or "demo"),
                    currency=str(account.get("currency") or "GBP"),
                    free_cash=float(account.get("free") or 0.0),
                    invested=float(account.get("invested") or 0.0),
                    total_equity=float(account.get("total") or 0.0),
                    ppl=float(account.get("ppl") or 0.0),
                    result=float(account.get("result") or 0.0),
                    synced_at=now,
                )
            )
            await sess.execute(delete(BrokerHolding).where(BrokerHolding.broker == broker))
            rows = [
                BrokerHolding(
                    broker=broker,
                    ticker=str(p["ticker"]).upper(),
                    t212_ticker=str(p.get("t212_ticker") or ""),
                    name=str(p.get("name") or "")[:200],
                    isin=str(p.get("isin") or "")[:32],
                    quantity=float(p.get("quantity") or 0.0),
                    avg_price=float(p.get("avg_price") or 0.0),
                    current_price=float(p.get("current_price") or 0.0),
                    market_value=float(p.get("market_value") or 0.0),
                    ppl=float(p.get("ppl") or 0.0),
                    fx_ppl=float(p.get("fx_ppl") or 0.0),
                    pnl_pct=float(p.get("pnl_pct") or 0.0),
                    weight=float(p.get("weight") or 0.0),
                    currency=str(p.get("currency") or "GBP")[:8],
                    synced_at=now,
                )
                for p in positions
                if p.get("ticker")
            ]
            if rows:
                sess.add_all(rows)
            return len(rows)

    async def get_broker_portfolio(self, broker: str = "trading212") -> dict[str, Any]:
        async with self.db.session() as sess:
            acct = (
                await sess.execute(
                    select(BrokerAccountSnapshot)
                    .where(BrokerAccountSnapshot.broker == broker)
                    .order_by(desc(BrokerAccountSnapshot.synced_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            holdings = (
                await sess.execute(
                    select(BrokerHolding)
                    .where(BrokerHolding.broker == broker)
                    .order_by(desc(BrokerHolding.market_value))
                )
            ).scalars().all()

        return {
            "broker": broker,
            "synced_at": acct.synced_at.isoformat() if acct and acct.synced_at else None,
            "account": (
                {
                    "env": acct.env,
                    "currency": acct.currency,
                    "free": acct.free_cash,
                    "invested": acct.invested,
                    "total": acct.total_equity,
                    "ppl": acct.ppl,
                    "result": acct.result,
                }
                if acct
                else None
            ),
            "positions": [
                {
                    "ticker": h.ticker,
                    "t212_ticker": h.t212_ticker,
                    "name": h.name,
                    "isin": h.isin,
                    "quantity": h.quantity,
                    "avg_price": h.avg_price,
                    "current_price": h.current_price,
                    "market_value": h.market_value,
                    "ppl": h.ppl,
                    "fx_ppl": h.fx_ppl,
                    "pnl_pct": h.pnl_pct,
                    "weight": h.weight,
                    "currency": h.currency,
                }
                for h in holdings
            ],
        }

    # ── v3.0 Persistent Agent Checkpointer & Span Tracing ─────────────────────

    async def save_agent_checkpoint(self, state_dict: dict[str, Any]) -> int:
        """Persist thread metadata, latest step checkpoint, and full span waterfall atomically."""
        thread_id = str(state_dict["thread_id"])
        now = utc_now()
        question = str(state_dict.get("question") or "")
        status = str(state_dict.get("status") or "running")
        step = int(state_dict.get("step") or 0)
        pending = state_dict.get("pending_approval")
        pending_json = json.dumps(pending, ensure_ascii=False) if pending else None

        async with self.db.session() as sess:
            thread = (
                await sess.execute(select(AgentThread).where(AgentThread.thread_id == thread_id))
            ).scalar_one_or_none()
            if thread is None:
                thread = AgentThread(
                    thread_id=thread_id,
                    title=question[:160],
                    status=status,
                    lang=str(state_dict.get("lang") or "zh"),
                    total_steps=step,
                    total_prompt_tokens=int(state_dict.get("total_prompt_tokens") or 0),
                    total_completion_tokens=int(state_dict.get("total_completion_tokens") or 0),
                    self_corrections=int(state_dict.get("self_corrections") or 0),
                    final_answer=str(state_dict.get("final_answer") or ""),
                    pending_approval_json=pending_json,
                    created_at=now,
                    updated_at=now,
                )
                sess.add(thread)
            else:
                thread.status = status
                thread.total_steps = step
                thread.total_prompt_tokens = int(state_dict.get("total_prompt_tokens") or 0)
                thread.total_completion_tokens = int(state_dict.get("total_completion_tokens") or 0)
                thread.self_corrections = int(state_dict.get("self_corrections") or 0)
                if state_dict.get("final_answer"):
                    thread.final_answer = str(state_dict["final_answer"])
                thread.pending_approval_json = pending_json
                thread.updated_at = now

            cp = AgentCheckpoint(
                thread_id=thread_id,
                step=step,
                status=status,
                state_json=json.dumps(state_dict, ensure_ascii=False, default=str),
                created_at=now,
            )
            sess.add(cp)

            spans = state_dict.get("spans") or []
            if isinstance(spans, list):
                await sess.execute(
                    delete(AgentSpanRecord).where(AgentSpanRecord.thread_id == thread_id)
                )
                span_rows = [
                    AgentSpanRecord(
                        thread_id=thread_id,
                        span_id=str(sp.get("span_id") or ""),
                        step=int(sp.get("step") or 0),
                        kind=str(sp.get("kind") or "reasoning"),
                        name=str(sp.get("name") or ""),
                        status=str(sp.get("status") or "ok"),
                        input_json=json.dumps(sp.get("input_data") or {}, ensure_ascii=False, default=str),
                        output_json=json.dumps(sp.get("output_summary") or {}, ensure_ascii=False, default=str),
                        duration_ms=int(sp.get("duration_ms") or 0),
                        prompt_tokens=int(sp.get("prompt_tokens") or 0),
                        completion_tokens=int(sp.get("completion_tokens") or 0),
                        created_at=parse_iso_utc(sp.get("timestamp")) or now,
                    )
                    for sp in spans
                    if isinstance(sp, dict)
                ]
                if span_rows:
                    sess.add_all(span_rows)

            await sess.flush()
            return cp.id

    async def get_latest_checkpoint(self, thread_id: str) -> dict[str, Any] | None:
        async with self.db.session() as sess:
            row = (
                await sess.execute(
                    select(AgentCheckpoint)
                    .where(AgentCheckpoint.thread_id == thread_id)
                    .order_by(desc(AgentCheckpoint.id))
                    .limit(1)
                )
            ).scalar_one_or_none()
        if row is None:
            return None
        return json.loads(row.state_json)

    async def list_agent_threads(self, limit: int = 30) -> list[dict[str, Any]]:
        async with self.db.session() as sess:
            rows = (
                await sess.execute(
                    select(AgentThread).order_by(desc(AgentThread.updated_at)).limit(limit)
                )
            ).scalars().all()
        return [
            {
                "thread_id": r.thread_id,
                "title": r.title,
                "status": r.status,
                "lang": r.lang,
                "total_steps": r.total_steps,
                "total_tokens": r.total_prompt_tokens + r.total_completion_tokens,
                "prompt_tokens": r.total_prompt_tokens,
                "completion_tokens": r.total_completion_tokens,
                "self_corrections": r.self_corrections,
                "final_answer": r.final_answer,
                "pending_approval": json.loads(r.pending_approval_json)
                if r.pending_approval_json
                else None,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ]

    async def get_agent_thread_detail(self, thread_id: str) -> dict[str, Any] | None:
        async with self.db.session() as sess:
            thread = (
                await sess.execute(select(AgentThread).where(AgentThread.thread_id == thread_id))
            ).scalar_one_or_none()
            if thread is None:
                return None
            spans = (
                await sess.execute(
                    select(AgentSpanRecord)
                    .where(AgentSpanRecord.thread_id == thread_id)
                    .order_by(AgentSpanRecord.id)
                )
            ).scalars().all()
            cp = (
                await sess.execute(
                    select(AgentCheckpoint)
                    .where(AgentCheckpoint.thread_id == thread_id)
                    .order_by(desc(AgentCheckpoint.id))
                    .limit(1)
                )
            ).scalar_one_or_none()

        latest_state = json.loads(cp.state_json) if cp else {}
        return {
            "thread_id": thread.thread_id,
            "title": thread.title,
            "status": thread.status,
            "lang": thread.lang,
            "total_steps": thread.total_steps,
            "usage": {
                "prompt_tokens": thread.total_prompt_tokens,
                "completion_tokens": thread.total_completion_tokens,
                "total_tokens": thread.total_prompt_tokens + thread.total_completion_tokens,
            },
            "self_corrections": thread.self_corrections,
            "final_answer": thread.final_answer,
            "pending_approval": json.loads(thread.pending_approval_json)
            if thread.pending_approval_json
            else None,
            "rag_hits": latest_state.get("rag_hits") or [],
            "messages": [
                m for m in (latest_state.get("messages") or []) if m.get("role") in ("user", "assistant")
            ],
            "spans": [
                {
                    "span_id": s.span_id,
                    "step": s.step,
                    "kind": s.kind,
                    "name": s.name,
                    "status": s.status,
                    "input_data": json.loads(s.input_json or "{}"),
                    "output_summary": json.loads(s.output_json or "{}"),
                    "duration_ms": s.duration_ms,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "timestamp": s.created_at.isoformat() if s.created_at else None,
                }
                for s in spans
            ],
            "created_at": thread.created_at.isoformat() if thread.created_at else None,
            "updated_at": thread.updated_at.isoformat() if thread.updated_at else None,
        }

    async def delete_agent_thread(self, thread_id: str) -> bool:
        async with self.db.session() as sess:
            existing = (
                await sess.execute(select(AgentThread).where(AgentThread.thread_id == thread_id))
            ).scalar_one_or_none()
            if existing is None:
                return False
            await sess.execute(delete(AgentSpanRecord).where(AgentSpanRecord.thread_id == thread_id))
            await sess.execute(delete(AgentCheckpoint).where(AgentCheckpoint.thread_id == thread_id))
            await sess.delete(existing)
        return True

    # ── Approved Rebalance Plans ──────────────────────────────────────────────

    async def save_rebalance_plan(
        self,
        *,
        strategy: str,
        cash_amount: float,
        currency: str,
        orders: list[dict[str, Any]],
        summary: str = "",
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        row = RebalancePlanRecord(
            thread_id=thread_id,
            strategy=strategy,
            cash_amount=float(cash_amount),
            currency=currency[:8],
            orders_json=json.dumps(orders, ensure_ascii=False),
            summary=summary,
            status="approved",
            created_at=now,
        )
        async with self.db.session() as sess:
            sess.add(row)
            await sess.flush()
            plan_id = row.id
        return {
            "id": plan_id,
            "thread_id": thread_id,
            "strategy": strategy,
            "cash_amount": float(cash_amount),
            "currency": currency,
            "orders": orders,
            "summary": summary,
            "status": "approved",
            "created_at": now.isoformat(),
        }

    async def list_rebalance_plans(self, limit: int = 20) -> list[dict[str, Any]]:
        async with self.db.session() as sess:
            rows = (
                await sess.execute(
                    select(RebalancePlanRecord)
                    .order_by(desc(RebalancePlanRecord.created_at))
                    .limit(limit)
                )
            ).scalars().all()
        return [
            {
                "id": r.id,
                "thread_id": r.thread_id,
                "strategy": r.strategy,
                "cash_amount": r.cash_amount,
                "currency": r.currency,
                "orders": json.loads(r.orders_json or "[]"),
                "summary": r.summary,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]

    # ── Long-Term User Profile & Episodic Memory ──────────────────────────────

    async def upsert_agent_memory(
        self,
        *,
        memory_key: str,
        category: str,
        content: str,
        source_thread_id: str | None = None,
        confidence: float = 1.0,
    ) -> dict[str, Any]:
        norm_key = memory_key.strip().lower()[:96]
        now = utc_now()
        async with self.db.session() as sess:
            existing = (
                await sess.execute(
                    select(AgentMemoryRecord).where(AgentMemoryRecord.memory_key == norm_key)
                )
            ).scalar_one_or_none()
            if existing is None:
                row = AgentMemoryRecord(
                    memory_key=norm_key,
                    category=category[:32],
                    content=content.strip(),
                    source_thread_id=source_thread_id,
                    confidence=float(confidence),
                    created_at=now,
                    updated_at=now,
                )
                sess.add(row)
                await sess.flush()
                rec = row
            else:
                existing.category = category[:32]
                existing.content = content.strip()
                if source_thread_id:
                    existing.source_thread_id = source_thread_id
                existing.confidence = float(confidence)
                existing.updated_at = now
                await sess.flush()
                rec = existing
            return {
                "id": rec.id,
                "memory_key": rec.memory_key,
                "category": rec.category,
                "content": rec.content,
                "source_thread_id": rec.source_thread_id,
                "confidence": rec.confidence,
                "created_at": rec.created_at.isoformat() if rec.created_at else None,
                "updated_at": rec.updated_at.isoformat() if rec.updated_at else None,
            }

    async def list_agent_memories(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        async with self.db.session() as sess:
            stmt = select(AgentMemoryRecord).order_by(desc(AgentMemoryRecord.updated_at)).limit(limit)
            if category:
                stmt = stmt.where(AgentMemoryRecord.category == category.strip().lower())
            rows = (await sess.execute(stmt)).scalars().all()
        return [
            {
                "id": r.id,
                "memory_key": r.memory_key,
                "category": r.category,
                "content": r.content,
                "source_thread_id": r.source_thread_id,
                "confidence": r.confidence,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ]

    async def delete_agent_memory(self, memory_id: int) -> bool:
        async with self.db.session() as sess:
            row = (
                await sess.execute(
                    select(AgentMemoryRecord).where(AgentMemoryRecord.id == int(memory_id))
                )
            ).scalar_one_or_none()
            if row is None:
                return False
            await sess.delete(row)
        return True
