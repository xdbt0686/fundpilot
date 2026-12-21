"""Trading 212 strictly READ-ONLY Public API client (Invest / ISA / Practice).

Security guarantees:
  - Implements GET endpoints ONLY (no order placement or fund transfer methods exist).
  - Credentials are read exclusively from environment variables / local gitignored .env.
  - Supports HTTP Basic Auth (API_KEY:API_SECRET) per current Trading 212 v0 API spec.
  - Caches /equity/metadata/instruments locally for 24h to respect rate limits.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import requests
from requests.auth import HTTPBasicAuth

from fundpilot.config import (
    T212_INSTRUMENTS_CACHE_FILE,
    get_t212_config,
    load_json,
    save_json,
    utc_now_iso,
)
from fundpilot.data.price_provider import SYMBOL_OVERRIDES

logger = logging.getLogger(__name__)

T212_BASE_URLS: dict[str, str] = {
    "demo": "https://demo.trading212.com/api/v0",
    "live": "https://live.trading212.com/api/v0",
}

_INSTRUMENTS_CACHE_TTL_SEC = 24 * 3600

# Reverse lookup for LSE overrides (e.g. HMWO -> HMWS, XNAQ -> XNAQ)
_KNOWN_UK_BASE_TICKERS = frozenset(SYMBOL_OVERRIDES.keys())
_LSE_EXCHANGE_ALIAS: dict[str, str] = {"HMWO": "HMWS"}

# Common T212 suffix patterns:
#   AAPL_US_EQ  -> US equity ("AAPL")
#   XNAQl_EQ    -> LSE equity/ETF ("XNAQ" or "BP.L")
#   VWCEd_EQ    -> Xetra/DE ("VWCE.DE")
#   ASMLa_EQ    -> Euronext Amsterdam ("ASML.AS")
#   MCp_EQ      -> Euronext Paris ("MC.PA")
_T212_US_RE = re.compile(r"^([A-Z0-9.\-]+)_US_EQ$")
_T212_EXCH_RE = re.compile(r"^([A-Z0-9]+)([a-z])_EQ$")
_EXCH_CHAR_TO_YF: dict[str, str] = {
    "l": ".L",
    "d": ".DE",
    "a": ".AS",
    "p": ".PA",
    "m": ".MI",
    "s": ".SW",
}


class Trading212Error(RuntimeError):
    """Raised when Trading 212 API authentication, rate limiting, or network calls fail."""


def map_t212_ticker(
    t212_ticker: str,
    instrument_meta: dict[str, Any] | None = None,
) -> str:
    """Map a Trading 212 internal ticker (e.g. 'XNAQl_EQ', 'AAPL_US_EQ') to a FundPilot ticker."""
    raw = t212_ticker.strip()
    if not raw:
        return ""

    # 1. Check instrument metadata shortName if available
    short_name = ""
    if isinstance(instrument_meta, dict):
        short_name = str(instrument_meta.get("shortName") or "").upper().strip()

    # 2. US equities: AAPL_US_EQ -> AAPL
    m_us = _T212_US_RE.match(raw)
    if m_us:
        return (short_name or m_us.group(1)).replace("_", "-")

    # 3. European / LSE suffix pattern: XNAQl_EQ, BPl_EQ, VWCEd_EQ
    m_exch = _T212_EXCH_RE.match(raw)
    if m_exch:
        base = (short_name or m_exch.group(1)).upper()
        exch_char = m_exch.group(2)
        if exch_char == "l":
            aliased = _LSE_EXCHANGE_ALIAS.get(base, base)
            if aliased in _KNOWN_UK_BASE_TICKERS:
                return aliased
            return f"{base}.L"
        suffix = _EXCH_CHAR_TO_YF.get(exch_char, "")
        return f"{base}{suffix}" if suffix else base

    if short_name:
        return short_name
    return raw.split("_")[0].upper()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


class Trading212Client:
    """Strictly read-only HTTP client for Trading 212 Public API v0."""

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        env: str | None = None,
        *,
        timeout: float = 15.0,
    ) -> None:
        cfg = get_t212_config()
        self.api_key = (api_key if api_key is not None else cfg["api_key"]).strip()
        self.api_secret = (api_secret if api_secret is not None else cfg["api_secret"]).strip()
        resolved_env = (env if env is not None else cfg["env"]).strip().lower()
        self.env = resolved_env if resolved_env in T212_BASE_URLS else "demo"
        self.base_url = T212_BASE_URLS[self.env]
        self.timeout = timeout
        self._session = requests.Session()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get(self, endpoint: str) -> Any:
        if not self.api_key:
            raise Trading212Error(
                "Trading 212 API credentials not configured. "
                "Set TRADING212_API_KEY and TRADING212_API_SECRET in .env."
            )

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = {"Accept": "application/json"}
        auth = None
        if self.api_secret:
            auth = HTTPBasicAuth(self.api_key, self.api_secret)
        else:
            # Backward compatibility for legacy single-key Trading 212 tokens
            headers["Authorization"] = self.api_key

        resp = self._session.get(url, headers=headers, auth=auth, timeout=self.timeout)
        if resp.status_code == 401:
            raise Trading212Error(
                f"Trading 212 authentication failed (401) on '{self.env}' environment. "
                "Verify API key, API secret, and TRADING212_ENV (demo vs live)."
            )
        if resp.status_code == 403:
            raise Trading212Error(
                "Trading 212 permission denied (403). Ensure Account & Portfolio read scopes are enabled."
            )
        if resp.status_code == 429:
            raise Trading212Error("Trading 212 rate limit exceeded (429). Please retry in a few seconds.")
        if not resp.ok:
            raise Trading212Error(f"Trading 212 API error {resp.status_code}: {resp.text[:200]}")

        return resp.json()

    def get_instruments_map(self, *, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
        """Fetch and cache Trading 212 instrument metadata keyed by internal ticker."""
        if not force_refresh:
            cached = load_json(T212_INSTRUMENTS_CACHE_FILE, {})
            if isinstance(cached, dict):
                saved_at = _safe_float(cached.get("saved_at"), 0.0)
                items = cached.get("items")
                if isinstance(items, dict) and (time.time() - saved_at) < _INSTRUMENTS_CACHE_TTL_SEC:
                    return items

        try:
            raw_list = self._get("/equity/metadata/instruments")
            if not isinstance(raw_list, list):
                return {}
            mapping = {
                str(item["ticker"]): {
                    "ticker": item.get("ticker"),
                    "shortName": item.get("shortName"),
                    "name": item.get("name"),
                    "isin": item.get("isin"),
                    "currencyCode": item.get("currencyCode"),
                    "type": item.get("type"),
                }
                for item in raw_list
                if isinstance(item, dict) and item.get("ticker")
            }
            save_json(
                T212_INSTRUMENTS_CACHE_FILE,
                {"saved_at": time.time(), "items": mapping},
            )
            return mapping
        except Exception as exc:
            logger.warning("Could not refresh T212 instruments metadata (using heuristics): %s", exc)
            return {}

    def get_account_summary(self) -> dict[str, Any]:
        """Fetch account cash, invested capital, total equity, and unrealized PnL."""
        # Support both /equity/account/cash and newer /equity/account/info schemas
        raw: dict[str, Any] = {}
        try:
            data = self._get("/equity/account/cash")
            if isinstance(data, dict):
                raw = data
        except Trading212Error:
            data = self._get("/equity/account/info")
            if isinstance(data, dict):
                raw = data

        currency = str(raw.get("currencyCode") or raw.get("currency") or "GBP")
        return {
            "env": self.env,
            "currency": currency,
            "free": round(_safe_float(raw.get("free")), 2),
            "invested": round(_safe_float(raw.get("invested")), 2),
            "total": round(_safe_float(raw.get("total")), 2),
            "ppl": round(_safe_float(raw.get("ppl")), 2),
            "result": round(_safe_float(raw.get("result")), 2),
            "pie_cash": round(_safe_float(raw.get("pieCash")), 2),
        }

    def get_portfolio_positions(
        self,
        instruments_map: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all open equity/ETF positions normalized with market values and portfolio weights."""
        raw_positions = self._get("/equity/portfolio")
        if not isinstance(raw_positions, list):
            return []

        inst_map = instruments_map if instruments_map is not None else self.get_instruments_map()
        normalized: list[dict[str, Any]] = []

        for item in raw_positions:
            if not isinstance(item, dict) or not item.get("ticker"):
                continue
            t212_tk = str(item["ticker"])
            meta = inst_map.get(t212_tk)
            ticker = map_t212_ticker(t212_tk, meta)

            qty = _safe_float(item.get("quantity"))
            avg_price = _safe_float(item.get("averagePrice"))
            cur_price = _safe_float(item.get("currentPrice"))
            ppl = _safe_float(item.get("ppl"))
            fx_ppl = _safe_float(item.get("fxPpl"))
            currency = str((meta or {}).get("currencyCode") or "GBP")

            # Normalize GBX (pence) quotes to GBP when estimating market value
            price_scale = 0.01 if currency == "GBX" else 1.0
            market_value = max(0.0, qty * cur_price * price_scale)
            cost_basis = max(0.0, qty * avg_price * price_scale)
            pnl_pct = ((cur_price - avg_price) / avg_price * 100.0) if avg_price > 0 else 0.0

            normalized.append(
                {
                    "ticker": ticker,
                    "t212_ticker": t212_tk,
                    "name": str((meta or {}).get("name") or ticker),
                    "isin": str((meta or {}).get("isin") or ""),
                    "quantity": round(qty, 6),
                    "avg_price": round(avg_price, 4),
                    "current_price": round(cur_price, 4),
                    "market_value": round(market_value, 2),
                    "cost_basis": round(cost_basis, 2),
                    "ppl": round(ppl, 2),
                    "fx_ppl": round(fx_ppl, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "currency": currency,
                    "weight": 0.0,
                }
            )

        total_mv = sum(p["market_value"] for p in normalized)
        if total_mv > 0:
            for pos in normalized:
                pos["weight"] = round(pos["market_value"] / total_mv, 6)

        normalized.sort(key=lambda p: p["market_value"], reverse=True)
        return normalized

    def sync_snapshot(self) -> dict[str, Any]:
        """Perform a full read-only sync of account balances and normalized portfolio positions."""
        instruments = self.get_instruments_map()
        account = self.get_account_summary()
        positions = self.get_portfolio_positions(instruments_map=instruments)
        return {
            "broker": "trading212",
            "env": self.env,
            "synced_at": utc_now_iso(),
            "account": account,
            "positions": positions,
        }
