"""Async SQLAlchemy 2.0 persistence layer and observability repositories."""

from __future__ import annotations

from fundpilot.db.models import (
    AgentCheckpoint,
    AgentMemoryRecord,
    AgentRun,
    AgentSpanRecord,
    AgentThread,
    AlertRecord,
    Base,
    BrokerAccountSnapshot,
    BrokerHolding,
    FocusTicker,
    PortfolioHolding,
    PriceSnapshot,
    RagDocumentRecord,
    RebalancePlanRecord,
)
from fundpilot.db.repository import FundPilotRepository
from fundpilot.db.session import DatabaseManager, get_db_manager

__all__ = [
    "AgentCheckpoint",
    "AgentMemoryRecord",
    "AgentRun",
    "AgentSpanRecord",
    "AgentThread",
    "AlertRecord",
    "Base",
    "BrokerAccountSnapshot",
    "BrokerHolding",
    "DatabaseManager",
    "FocusTicker",
    "FundPilotRepository",
    "PortfolioHolding",
    "PriceSnapshot",
    "RagDocumentRecord",
    "RebalancePlanRecord",
    "get_db_manager",
]
