"""Event-driven market/alert bus backed by Redis Pub/Sub with zero-config in-memory fallback."""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fundpilot.config import get_redis_url, utc_now_iso

logger = logging.getLogger(__name__)

EVENTS_CHANNEL = "fundpilot:events"
SNAPSHOT_CACHE_KEY = "fundpilot:last_snapshot"


class BaseEventBus(ABC):
    """Abstract async event bus decoupling market workers from WebSocket broadcast nodes."""

    backend_name: str = "base"

    @abstractmethod
    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish an event to all subscribers."""

    @abstractmethod
    async def cache_snapshot(self, snapshot: dict[str, Any], ttl_seconds: int = 300) -> None:
        """Store the latest market snapshot in shared cache."""

    @abstractmethod
    async def get_cached_snapshot(self) -> dict[str, Any] | None:
        """Retrieve cached market snapshot if present."""

    @abstractmethod
    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        """Yield an async queue receiving live published events."""
        yield asyncio.Queue()  # pragma: no cover

    async def close(self) -> None:
        """Release underlying connections cleanly."""
        logger.debug("EventBus %s closed", self.backend_name)


class InMemoryEventBus(BaseEventBus):
    """Zero-dependency local async broadcast bus for single-node deployments and tests."""

    backend_name = "memory"

    def __init__(self, max_queue_size: int = 64) -> None:
        self._max_queue_size = max_queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._cached_snapshot: dict[str, Any] | None = None

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        envelope = {"type": event_type, "payload": payload, "ts": utc_now_iso()}
        stale: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(envelope)
            except Exception:
                stale.append(q)
        for q in stale:
            self._subscribers.discard(q)

    async def cache_snapshot(self, snapshot: dict[str, Any], ttl_seconds: int = 300) -> None:
        self._cached_snapshot = dict(snapshot)

    async def get_cached_snapshot(self) -> dict[str, Any] | None:
        return dict(self._cached_snapshot) if self._cached_snapshot is not None else None

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.add(q)
        try:
            yield q
        finally:
            self._subscribers.discard(q)


class RedisEventBus(BaseEventBus):
    """Multi-instance event bus and snapshot cache powered by redis.asyncio Pub/Sub."""

    backend_name = "redis"

    def __init__(self, redis_url: str) -> None:
        import redis.asyncio as aioredis

        self._redis_url = redis_url
        self._client = aioredis.from_url(redis_url, decode_responses=True)

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        envelope = {"type": event_type, "payload": payload, "ts": utc_now_iso()}
        await self._client.publish(EVENTS_CHANNEL, json.dumps(envelope, ensure_ascii=False))

    async def cache_snapshot(self, snapshot: dict[str, Any], ttl_seconds: int = 300) -> None:
        await self._client.setex(
            SNAPSHOT_CACHE_KEY,
            max(1, ttl_seconds),
            json.dumps(snapshot, ensure_ascii=False),
        )

    async def get_cached_snapshot(self) -> dict[str, Any] | None:
        raw = await self._client.get(SNAPSHOT_CACHE_KEY)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        pubsub = self._client.pubsub()
        await pubsub.subscribe(EVENTS_CHANNEL)

        async def _reader() -> None:
            try:
                async for msg in pubsub.listen():
                    if msg.get("type") != "message":
                        continue
                    try:
                        parsed = json.loads(msg["data"])
                        if q.full():
                            q.get_nowait()
                        q.put_nowait(parsed)
                    except Exception:
                        continue
            except asyncio.CancelledError:
                pass

        task = asyncio.create_task(_reader())
        try:
            yield q
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await pubsub.unsubscribe(EVENTS_CHANNEL)
            await pubsub.aclose()

    async def close(self) -> None:
        await self._client.aclose()


def create_event_bus(redis_url: str | None = None) -> BaseEventBus:
    """Create RedisEventBus when FUNDPILOT_REDIS_URL is configured and redis is installed."""
    url = redis_url or get_redis_url()
    if url:
        try:
            import redis.asyncio  # noqa: F401

            logger.info("Using RedisEventBus (%s)", url)
            return RedisEventBus(url)
        except ImportError:
            logger.warning("FUNDPILOT_REDIS_URL set but 'redis' package missing; using InMemoryEventBus")
    return InMemoryEventBus()
