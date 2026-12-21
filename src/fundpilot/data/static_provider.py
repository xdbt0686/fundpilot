"""Static ETF profile loader and normalizer with thread-safe in-memory caching."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fundpilot.config import ETFS_FILE, load_json
from fundpilot.schemas import ETFProfile

_LOCK = threading.Lock()
_CACHE: dict[str, ETFProfile] | None = None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def normalize_etf(raw: dict[str, Any]) -> ETFProfile:
    """Normalize a raw ETF dictionary into a standard ETFProfile schema."""
    if not raw:
        return {}

    return {
        "ticker": str(raw.get("ticker", "")).upper().strip(),
        "name": str(raw.get("name", "")),
        "isin": str(raw.get("isin", "")),
        "provider": str(raw.get("provider", "")),
        "index_tracked": str(raw.get("index_tracked", "")),
        "region_scope": str(raw.get("region_scope", "")),
        "includes_emerging_markets": bool(raw.get("includes_emerging_markets", False)),
        "ter": _safe_float(raw.get("ter"), 0.0),
        "distribution_policy": str(raw.get("distribution_policy", "")),
        "replication_method": str(raw.get("replication_method", "")),
        "fund_domicile": str(raw.get("fund_domicile", "")),
        "fund_size_gbp_m": _safe_float(raw.get("fund_size_gbp_m"), 0.0),
        "core_role": str(raw.get("core_role", "")),
        "notes": str(raw.get("notes", "")),
    }


def _load_index(path: Path = ETFS_FILE) -> dict[str, ETFProfile]:
    global _CACHE
    with _LOCK:
        if _CACHE is None:
            raw_list = load_json(path, [])
            if not isinstance(raw_list, list):
                raw_list = []
            _CACHE = {}
            for item in raw_list:
                if isinstance(item, dict) and item.get("ticker"):
                    profile = normalize_etf(item)
                    _CACHE[profile["ticker"]] = profile
        return _CACHE


def clear_profile_cache() -> None:
    """Reset the in-memory ETF profile cache (useful for tests or hot reload)."""
    global _CACHE
    with _LOCK:
        _CACHE = None


def load_all_etf_profiles() -> list[ETFProfile]:
    return [dict(profile) for profile in _load_index().values()]


def get_etf_profile(ticker: str) -> ETFProfile | None:
    key = ticker.upper().strip()
    profile = _load_index().get(key)
    return dict(profile) if profile is not None else None
