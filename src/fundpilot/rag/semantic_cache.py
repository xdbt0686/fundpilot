"""Semantic Cache backed by dense cosine similarity with TTL expiration and LRU eviction."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from fundpilot.rag.embedder import BaseEmbedder, HashingDenseEmbedder


@dataclass
class _CacheEntry:
    key_scope: str  # "{mode}:{lang}"
    query: str
    vector: np.ndarray
    payload: dict[str, Any]
    expires_at: float
    last_used: float


class SemanticCache:
    """Thread-safe vector similarity cache to avoid redundant LLM calls for equivalent queries."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        *,
        similarity_threshold: float = 0.92,
        ttl_seconds: float = 300.0,
        max_entries: int = 256,
    ) -> None:
        self.embedder = embedder or HashingDenseEmbedder()
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: list[_CacheEntry] = []
        self._hits = 0
        self._misses = 0

    def _prune_expired_unlocked(self, now: float) -> None:
        self._entries = [e for e in self._entries if e.expires_at > now]

    def get(
        self,
        query: str,
        *,
        mode: str = "fast",
        lang: str = "zh",
    ) -> tuple[dict[str, Any] | None, float]:
        """Look up a semantically equivalent cached payload; returns (payload, similarity)."""
        cleaned = query.strip()
        if not cleaned:
            return None, 0.0

        scope = f"{mode}:{lang}"
        q_vec = self.embedder.encode([cleaned])[0]
        now = time.monotonic()

        with self._lock:
            self._prune_expired_unlocked(now)
            best_entry: _CacheEntry | None = None
            best_sim = -1.0

            for entry in self._entries:
                if entry.key_scope != scope:
                    continue
                sim = float(np.dot(q_vec, entry.vector))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            if best_entry is not None and best_sim >= self.similarity_threshold:
                best_entry.last_used = now
                self._hits += 1
                return dict(best_entry.payload), round(best_sim, 4)

            self._misses += 1
            return None, round(max(0.0, best_sim), 4)

    def put(
        self,
        query: str,
        payload: dict[str, Any],
        *,
        mode: str = "fast",
        lang: str = "zh",
    ) -> None:
        cleaned = query.strip()
        if not cleaned or self.ttl_seconds <= 0:
            return

        scope = f"{mode}:{lang}"
        q_vec = self.embedder.encode([cleaned])[0]
        now = time.monotonic()

        with self._lock:
            self._prune_expired_unlocked(now)
            # Update existing identical query in same scope
            for entry in self._entries:
                if entry.key_scope == scope and entry.query.lower() == cleaned.lower():
                    entry.vector = q_vec
                    entry.payload = dict(payload)
                    entry.expires_at = now + self.ttl_seconds
                    entry.last_used = now
                    return

            if len(self._entries) >= self.max_entries:
                self._entries.sort(key=lambda e: e.last_used)
                self._entries.pop(0)

            self._entries.append(
                _CacheEntry(
                    key_scope=scope,
                    query=cleaned,
                    vector=q_vec,
                    payload=dict(payload),
                    expires_at=now + self.ttl_seconds,
                    last_used=now,
                )
            )

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._prune_expired_unlocked(time.monotonic())
            total = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "similarity_threshold": self.similarity_threshold,
                "ttl_seconds": self.ttl_seconds,
            }
