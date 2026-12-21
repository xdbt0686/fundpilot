"""Centralized configuration, paths, time utilities, atomic JSON I/O, and logging."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# ── Paths ─────────────────────────────────────────────────────────────────────

def _resolve_project_root() -> Path:
    env_home = os.getenv("FUNDPILOT_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    # src/fundpilot/config.py -> parents[2] == repo root
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data").exists() or (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd().resolve()


BASE_DIR: Path = _resolve_project_root()
DATA_DIR: Path = BASE_DIR / "data"
FRONTEND_DIR: Path = BASE_DIR / "frontend"
CHARTS_DIR: Path = DATA_DIR / "charts"
INTENT_MODEL_DIR: Path = DATA_DIR / "intent_model"
RAG_INDEX_DIR: Path = DATA_DIR / "rag_index"
DOCS_DIR: Path = DATA_DIR / "docs"

ETFS_FILE: Path = DATA_DIR / "etfs.json"
WATCHLIST_FILE: Path = DATA_DIR / "watchlist.json"
LAST_SNAPSHOT_FILE: Path = DATA_DIR / "last_snapshot.json"
PRICE_CACHE_FILE: Path = DATA_DIR / "price_cache.json"
T212_INSTRUMENTS_CACHE_FILE: Path = DATA_DIR / "t212_instruments_cache.json"
MONITOR_STATE_FILE: Path = DATA_DIR / "monitor_state.json"
MONITOR_SETTINGS_FILE: Path = DATA_DIR / "monitor_settings.json"
DATABASE_FILE: Path = DATA_DIR / "fundpilot.db"

# Load local .env if present (never overrides explicit process environment variables)
try:
    from dotenv import load_dotenv as _load_dotenv

    _env_file = BASE_DIR / ".env"
    if _env_file.exists():
        _load_dotenv(_env_file, override=False)
except ImportError:
    pass

DEFAULT_WATCHLIST: list[str] = ["VUAG", "CSP1", "SWDA", "HMWS", "VWRP", "VWRL"]


def get_database_url() -> str:
    """Return SQLAlchemy async database URL (defaults to local SQLite; supports PostgreSQL)."""
    env_url = os.getenv("FUNDPILOT_DATABASE_URL", "").strip()
    if env_url:
        return env_url
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{DATABASE_FILE.as_posix()}"

# ── LLM Configuration ─────────────────────────────────────────────────────────

def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


def get_ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:14b")


def get_ollama_timeout() -> float | None:
    raw = os.getenv("OLLAMA_TIMEOUT", "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def get_llm_provider_name() -> str:
    """Active LLM provider: 'ollama' (default), 'openai', 'deepseek', or 'vllm'."""
    return os.getenv("FUNDPILOT_LLM_PROVIDER", "ollama").strip().lower() or "ollama"


def get_llm_base_url(provider: str | None = None) -> str:
    """Resolve OpenAI-compatible API base URL (including '/v1' suffix)."""
    explicit = os.getenv("FUNDPILOT_LLM_BASE_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    resolved = (provider or get_llm_provider_name()).lower()
    if resolved == "openai":
        return "https://api.openai.com/v1"
    if resolved == "deepseek":
        return "https://api.deepseek.com/v1"
    if resolved == "vllm":
        return os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
    return f"{get_ollama_base_url()}/v1"


def get_llm_api_key(provider: str | None = None) -> str:
    """Resolve optional Bearer API key for hosted OpenAI-compatible providers."""
    explicit = os.getenv("FUNDPILOT_LLM_API_KEY", "").strip()
    if explicit:
        return explicit
    resolved = (provider or get_llm_provider_name()).lower()
    if resolved == "openai":
        return os.getenv("OPENAI_API_KEY", "").strip()
    if resolved == "deepseek":
        return os.getenv("DEEPSEEK_API_KEY", "").strip()
    return ""


def get_llm_model() -> str:
    """Resolve active LLM model name (FUNDPILOT_LLM_MODEL overrides OLLAMA_MODEL)."""
    return os.getenv("FUNDPILOT_LLM_MODEL", "").strip() or get_ollama_model()


def get_embed_model_name() -> str:
    return os.getenv("FUNDPILOT_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")


def get_rerank_model_name() -> str:
    return os.getenv("FUNDPILOT_RERANK_MODEL", "BAAI/bge-reranker-base")


def get_rag_backend() -> str:
    """'auto' (use CUDA/CPU sentence-transformers if installed else hashing), 'neural', or 'light'."""
    return os.getenv("FUNDPILOT_RAG_BACKEND", "auto").strip().lower()


def get_redis_url() -> str | None:
    """Optional Redis connection URL (e.g. redis://localhost:6379/0) for Pub/Sub & cache."""
    raw = os.getenv("FUNDPILOT_REDIS_URL", "").strip()
    return raw or None


def get_t212_config() -> dict[str, str]:
    """Read Trading 212 read-only API configuration from environment / .env."""
    env = os.getenv("TRADING212_ENV", "demo").strip().lower()
    if env not in ("demo", "live"):
        env = "demo"
    return {
        "env": env,
        "api_key": os.getenv("TRADING212_API_KEY", "").strip(),
        "api_secret": os.getenv("TRADING212_API_SECRET", "").strip(),
    }


def save_t212_config(
    *,
    env: str,
    api_key: str,
    api_secret: str = "",
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Persist Trading 212 credentials to local gitignored .env and hot-reload os.environ."""
    resolved_env = env.strip().lower()
    if resolved_env not in ("demo", "live"):
        resolved_env = "demo"
    clean_key = api_key.strip()
    clean_secret = api_secret.strip()

    target = env_path or (BASE_DIR / ".env")
    existing_lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    updates = {
        "TRADING212_ENV": resolved_env,
        "TRADING212_API_KEY": clean_key,
        "TRADING212_API_SECRET": clean_secret,
    }
    seen: set[str] = set()
    new_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(line)

    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")

    target.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")

    # Hot-apply to current process so no server restart is needed
    os.environ["TRADING212_ENV"] = resolved_env
    os.environ["TRADING212_API_KEY"] = clean_key
    os.environ["TRADING212_API_SECRET"] = clean_secret

    return {
        "configured": bool(clean_key),
        "has_secret": bool(clean_secret),
        "env": resolved_env,
    }


# ── Monitor Settings ──────────────────────────────────────────────────────────

class MonitorSettings(BaseModel):
    """Single source of truth for monitoring & alert thresholds."""

    poll_interval_seconds: int = Field(default=300, ge=5)
    ai_cooldown_minutes: int = Field(default=10, ge=0)
    heartbeat_minutes: int = Field(default=30, ge=1)
    daily_move_alert_pct: float = Field(default=1.5, ge=0.0)
    daily_move_strong_pct: float = Field(default=3.0, ge=0.0)
    stale_data_minutes: int = Field(default=20, ge=1)
    reversal_pct: float = Field(default=1.0, ge=0.0)
    poll_max_workers: int = Field(default=8, ge=1, le=32)
    snapshot_ttl_seconds: int = Field(default=60, ge=0)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


DEFAULT_SETTINGS: dict[str, Any] = MonitorSettings().to_dict()


# ── Time Utilities (Timezone-safe UTC) ────────────────────────────────────────

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds")


def parse_iso_utc(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp and normalize to timezone-aware UTC.

    Naive timestamps are treated as UTC so subtraction never raises TypeError.
    """
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def minutes_between(old_ts: str | None, new_ts: str | None) -> float | None:
    """Return elapsed minutes between two ISO timestamps (new_ts - old_ts)."""
    a = parse_iso_utc(old_ts)
    b = parse_iso_utc(new_ts)
    if a is None or b is None:
        return None
    return (b - a).total_seconds() / 60.0


# ── Atomic JSON I/O ───────────────────────────────────────────────────────────

def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return default
        return json.loads(content)
    except Exception:
        return default


def save_json(path: Path, data: Any) -> None:
    """Atomically write JSON to disk to prevent partial reads by concurrent consumers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


# ── Watchlist & Settings Loaders ──────────────────────────────────────────────

def load_watchlist(path: Path = WATCHLIST_FILE) -> list[str]:
    data = load_json(path, {})
    items: list[Any] = []
    if isinstance(data, dict):
        raw = data.get("tickers") or data.get("watchlist") or []
        if isinstance(raw, list):
            items = raw
    elif isinstance(data, list):
        items = data

    cleaned = list(dict.fromkeys(str(x).upper().strip() for x in items if str(x).strip()))
    return cleaned if cleaned else list(DEFAULT_WATCHLIST)


def add_tickers_to_watchlist(new_tickers: list[str], path: Path = WATCHLIST_FILE) -> list[str]:
    """Append unique uppercase tickers into watchlist.json while preserving categories."""
    raw = load_json(path, {})
    current = load_watchlist(path)
    merged = list(dict.fromkeys(current + [t.upper().strip() for t in new_tickers if t.strip()]))
    if isinstance(raw, dict):
        raw["tickers"] = merged
        save_json(path, raw)
    else:
        save_json(path, {"tickers": merged})
    return merged


def load_settings(path: Path = MONITOR_SETTINGS_FILE) -> dict[str, Any]:
    overrides = load_json(path, {})
    merged = dict(DEFAULT_SETTINGS)
    if isinstance(overrides, dict):
        merged.update(overrides)
    try:
        return MonitorSettings.model_validate(merged).to_dict()
    except Exception:
        return merged


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging(level: str | None = None) -> None:
    resolved = (level or os.getenv("FUNDPILOT_LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(resolved)
        return
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
