"""Lightweight API security guardrails: optional local write token & sliding-window rate limiter."""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request


def get_api_write_token() -> str:
    """Return optional write-protection token from FUNDPILOT_API_TOKEN (empty = disabled locally)."""
    return os.getenv("FUNDPILOT_API_TOKEN", "").strip()


def verify_write_token(request: Request) -> None:
    """Enforce X-FundPilot-Token / Bearer token on sensitive write endpoints when configured."""
    expected = get_api_write_token()
    if not expected:
        return

    header_token = request.headers.get("X-FundPilot-Token", "").strip()
    if not header_token:
        auth = request.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            header_token = auth[7:].strip()

    if not header_token or not hmac.compare_digest(header_token, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API write token (set X-FundPilot-Token header).",
        )


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter for heavy AI/quant/write endpoints."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.setdefault(client_key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({self.max_requests} req / {int(self.window_seconds)}s). Please retry shortly.",
                )
            q.append(now)

    def check_request(self, request: Request, *, scope: str = "default") -> None:
        host = request.client.host if request.client else "local"
        self.check(f"{scope}:{host}")
