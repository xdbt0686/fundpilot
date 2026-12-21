"""SQLAlchemy 2.0 ORM models for market snapshots, alerts, agent runs, and holdings."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class PriceSnapshot(Base):
    """Persisted market price observation for historical analytics & auditing."""

    __tablename__ = "price_snapshots"
    __table_args__ = (Index("ix_price_snapshots_ticker_polled", "ticker", "polled_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    polled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    ticker: Mapped[str] = mapped_column(String(32), index=True)
    symbol: Mapped[str] = mapped_column(String(32), default="")
    asset_type: Mapped[str] = mapped_column(String(24), default="unknown")
    latest_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    previous_close: Mapped[float | None] = mapped_column(Float, nullable=True)
    daily_change_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    week_change_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    month_change_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    vs_ma20_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    volume: Mapped[int | None] = mapped_column(Integer, nullable=True)
    volume_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)


class AlertRecord(Base):
    """Persisted trigger alert event emitted during monitoring or inspection."""

    __tablename__ = "alert_records"
    __table_args__ = (Index("ix_alert_records_created_ticker", "created_at", "ticker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    event_type: Mapped[str] = mapped_column(String(48), index=True)
    severity: Mapped[str] = mapped_column(String(16), default="info")
    ticker: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(200), default="")
    message: Mapped[str] = mapped_column(Text, default="")
    extra_json: Mapped[str] = mapped_column(Text, default="{}")


class AgentRun(Base):
    """Observability trace for every Fast Router or 3-Layer Agent invocation."""

    __tablename__ = "agent_runs"
    __table_args__ = (Index("ix_agent_runs_created_mode", "created_at", "mode"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    mode: Mapped[str] = mapped_column(String(24), default="fast")
    lang: Mapped[str] = mapped_column(String(8), default="zh")
    question: Mapped[str] = mapped_column(Text)
    intent: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    plan_json: Mapped[str] = mapped_column(Text, default="[]")
    final_answer: Mapped[str] = mapped_column(Text, default="")
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    critic_passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class PortfolioHolding(Base):
    """User portfolio position for real PnL, weight, and Monte Carlo risk analysis."""

    __tablename__ = "portfolio_holdings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    shares: Mapped[float] = mapped_column(Float, default=0.0)
    avg_cost: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="GBP")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class RagDocumentRecord(Base):
    """Persisted financial news / factsheet source document for idempotent RAG ingestion."""

    __tablename__ = "rag_documents"
    __table_args__ = (Index("ix_rag_documents_ticker_published", "ticker", "published_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    ticker: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(300), default="")
    source: Mapped[str] = mapped_column(String(120), default="")
    url: Mapped[str] = mapped_column(Text, default="")
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    content: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class FocusTicker(Base):
    """User-starred priority tickers pinned to the top of the dashboard & AI focus context."""

    __tablename__ = "focus_tickers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    note: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class BrokerAccountSnapshot(Base):
    """Latest read-only cash & equity summary synced from an external broker (e.g. Trading 212)."""

    __tablename__ = "broker_account_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    broker: Mapped[str] = mapped_column(String(32), index=True)
    env: Mapped[str] = mapped_column(String(16), default="demo")
    currency: Mapped[str] = mapped_column(String(8), default="GBP")
    free_cash: Mapped[float] = mapped_column(Float, default=0.0)
    invested: Mapped[float] = mapped_column(Float, default=0.0)
    total_equity: Mapped[float] = mapped_column(Float, default=0.0)
    ppl: Mapped[float] = mapped_column(Float, default=0.0)
    result: Mapped[float] = mapped_column(Float, default=0.0)
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)


class BrokerHolding(Base):
    """Read-only position synced from an external broker with real market weights and PnL."""

    __tablename__ = "broker_holdings"
    __table_args__ = (Index("ix_broker_holdings_broker_ticker", "broker", "ticker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    broker: Mapped[str] = mapped_column(String(32), index=True)
    ticker: Mapped[str] = mapped_column(String(32), index=True)
    t212_ticker: Mapped[str] = mapped_column(String(48), default="")
    name: Mapped[str] = mapped_column(String(200), default="")
    isin: Mapped[str] = mapped_column(String(32), default="")
    quantity: Mapped[float] = mapped_column(Float, default=0.0)
    avg_price: Mapped[float] = mapped_column(Float, default=0.0)
    current_price: Mapped[float] = mapped_column(Float, default=0.0)
    market_value: Mapped[float] = mapped_column(Float, default=0.0)
    ppl: Mapped[float] = mapped_column(Float, default=0.0)
    fx_ppl: Mapped[float] = mapped_column(Float, default=0.0)
    pnl_pct: Mapped[float] = mapped_column(Float, default=0.0)
    weight: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="GBP")
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class AgentThread(Base):
    """Persistent v3.0 autonomous agent conversation/execution thread."""

    __tablename__ = "agent_threads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[str] = mapped_column(String(24), default="running", index=True)
    lang: Mapped[str] = mapped_column(String(8), default="zh")
    total_steps: Mapped[int] = mapped_column(Integer, default=0)
    total_prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    self_corrections: Mapped[int] = mapped_column(Integer, default=0)
    final_answer: Mapped[str] = mapped_column(Text, default="")
    pending_approval_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)


class AgentCheckpoint(Base):
    """Step-level serialized AgentState snapshot for durable pause/resume (HITL)."""

    __tablename__ = "agent_checkpoints"
    __table_args__ = (Index("ix_agent_checkpoints_thread_step", "thread_id", "step"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    step: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), default="running")
    state_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class AgentSpanRecord(Base):
    """Observable span record (reasoning, tool_call, critic, approval_gate) for waterfall tracing."""

    __tablename__ = "agent_spans"
    __table_args__ = (Index("ix_agent_spans_thread_step", "thread_id", "step"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    span_id: Mapped[str] = mapped_column(String(64), index=True)
    step: Mapped[int] = mapped_column(Integer, default=0)
    kind: Mapped[str] = mapped_column(String(32), default="reasoning")
    name: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(24), default="ok")
    input_json: Mapped[str] = mapped_column(Text, default="{}")
    output_json: Mapped[str] = mapped_column(Text, default="{}")
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class RebalancePlanRecord(Base):
    """Human-approved incremental buy-only rebalance plan (advisory checklist, never auto-trades)."""

    __tablename__ = "rebalance_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    strategy: Mapped[str] = mapped_column(String(32), default="risk_parity")
    cash_amount: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(8), default="GBP")
    orders_json: Mapped[str] = mapped_column(Text, default="[]")
    summary: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(24), default="approved")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)


class AgentMemoryRecord(Base):
    """Long-term user investment profile, preference, constraint, or decision memory."""

    __tablename__ = "agent_memories"
    __table_args__ = (Index("ix_agent_memories_category_updated", "category", "updated_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memory_key: Mapped[str] = mapped_column(String(96), unique=True, index=True)
    category: Mapped[str] = mapped_column(String(32), default="preference", index=True)
    content: Mapped[str] = mapped_column(Text, default="")
    source_thread_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)
