"""Async SQLAlchemy engine and session lifecycle management."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from fundpilot.config import get_database_url
from fundpilot.db.models import Base

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages an async SQLAlchemy engine and session factory with clean lifecycle control."""

    def __init__(self, database_url: str | None = None) -> None:
        self._database_url = database_url or get_database_url()
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def url(self) -> str:
        return self._database_url

    def _ensure_engine(self) -> None:
        if self._engine is None:
            self._engine = create_async_engine(self._database_url, echo=False, future=True)
            self._session_factory = async_sessionmaker(
                self._engine, expire_on_commit=False, class_=AsyncSession
            )

    async def init_db(self) -> None:
        self._ensure_engine()
        assert self._engine is not None
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database initialized (%s)", self._database_url)

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        self._ensure_engine()
        assert self._session_factory is not None
        async with self._session_factory() as sess:
            try:
                yield sess
                await sess.commit()
            except Exception:
                await sess.rollback()
                raise

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None


_DEFAULT_DB: DatabaseManager | None = None


def get_db_manager() -> DatabaseManager:
    global _DEFAULT_DB
    if _DEFAULT_DB is None:
        _DEFAULT_DB = DatabaseManager()
    return _DEFAULT_DB
