"""Concurrent price poller with atomic cache persistence and TTL snapshot reuse."""

from __future__ import annotations

import logging

from fundpilot.config import (
    LAST_SNAPSHOT_FILE,
    PRICE_CACHE_FILE,
    load_json,
    load_settings,
    load_watchlist,
    minutes_between,
    save_json,
    utc_now_iso,
)
from fundpilot.data.price_provider import fetch_prices_batch
from fundpilot.schemas import PollResult

logger = logging.getLogger(__name__)


def poll_once(
    watchlist: list[str] | None = None,
    *,
    max_workers: int | None = None,
    persist_cache: bool = True,
    persist_snapshot: bool = False,
) -> PollResult:
    """Concurrently fetch latest market prices for the given (or configured) watchlist."""
    tickers = watchlist if watchlist is not None else load_watchlist()
    settings = load_settings()
    workers = max_workers if max_workers is not None else int(settings.get("poll_max_workers", 8))

    logger.info("Polling %d tickers (workers=%d)...", len(tickers), workers)
    prices = fetch_prices_batch(tickers, max_workers=workers)
    snapshot: PollResult = {
        "polled_at": utc_now_iso(),
        "data": prices,
    }

    if persist_cache and prices:
        cache = load_json(PRICE_CACHE_FILE, {})
        if not isinstance(cache, dict):
            cache = {}
        cache.update(prices)
        save_json(PRICE_CACHE_FILE, cache)

    if persist_snapshot:
        save_json(LAST_SNAPSHOT_FILE, snapshot)

    return snapshot


def get_fresh_or_poll(
    watchlist: list[str] | None = None,
    *,
    ttl_seconds: int | None = None,
    force: bool = False,
) -> PollResult:
    """Return cached last_snapshot if fresh enough; otherwise poll concurrently and save."""
    settings = load_settings()
    ttl = int(settings.get("snapshot_ttl_seconds", 60)) if ttl_seconds is None else ttl_seconds

    if not force and ttl > 0:
        snapshot = load_json(LAST_SNAPSHOT_FILE, {})
        if isinstance(snapshot, dict) and snapshot.get("data") and snapshot.get("polled_at"):
            age_min = minutes_between(snapshot.get("polled_at"), utc_now_iso())
            if age_min is not None and 0 <= age_min * 60.0 <= ttl:
                logger.debug("Reusing fresh snapshot (age=%.1fs <= ttl=%ds)", age_min * 60.0, ttl)
                return snapshot

    return poll_once(watchlist, persist_cache=True, persist_snapshot=True)
