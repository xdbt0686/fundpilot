# FundPilot

A local AI agent and real-time web dashboard for monitoring ETFs, stocks, indices, and crypto — powered by a locally-running LLM (Ollama), concurrent market polling, and a PyTorch intent classifier.

---

## Key Highlights (v2.0 Clean Architecture)

- **Clean `src/fundpilot/` package layout** with `pyproject.toml`, unified configuration (`MonitorSettings`), atomic JSON persistence, timezone-safe UTC timestamps, and structured logging.
- **Concurrent market polling** (`ThreadPoolExecutor`) + TTL snapshot reuse for fast Web/CLI responses.
- **Unified symbol resolution** shared across price polling, K-line `/api/history/{ticker}`, and static chart generation (properly maps UK UCITS tickers like `VUAG` → `VUAG.L`, `HMWS` → `HMWO.L`).
- **Dual AI Q&A modes in Web & CLI**:
  - **Fast Router**: PyTorch character n-gram MLP + regex fallback routes queries to `overlap` / `compare` / `portfolio` / `ask` tools.
  - **3-Layer Agent**: `Planner → Executor (DAG + cached retries) → Critic (bilingual rules + LLM)`.
- **Modular frontend**: separated `index.html`, `styles.css`, and `app.js` with ticker filtering, mode switching, TradingView Lightweight Charts, and incremental WebSocket updates.

---

## Architecture

```
fundpilot/
├── pyproject.toml
├── start_agent.bat                 # Dynamic Windows launcher (no hardcoded paths)
├── main.py / web_main.py           # Backward-compatible entry wrappers
├── run_monitor_loop.py / once.py   # Backward-compatible monitor wrappers
├── data/
│   ├── watchlist.json              # Customisable asset watchlist
│   └── etfs.json                   # Static ETF metadata
├── frontend/
│   ├── index.html                  # Semantic dashboard layout
│   ├── styles.css                  # Dark theme styles
│   └── app.js                      # Modular client (i18n, Charts, WS, API)
├── src/fundpilot/
│   ├── config.py                   # Paths, MonitorSettings, UTC time, atomic JSON, logging
│   ├── schemas.py                  # TypedDict data contracts
│   ├── utils/json_extract.py       # Balanced JSON extractor for LLM outputs
│   ├── data/
│   │   ├── static_provider.py      # ETF profile loader & normalizer
│   │   └── price_provider.py       # Symbol resolution, concurrent quotes, OHLCV bars
│   ├── analytics/
│   │   ├── index_taxonomy.py       # Single source of truth for index families & overlaps
│   │   ├── overlap.py              # Pairwise ETF overlap analysis
│   │   ├── compare.py              # Side-by-side ETF comparison
│   │   ├── portfolio.py            # Portfolio composition & concentration warnings
│   │   └── chart.py                # mplfinance K-line charts & trend summaries
│   ├── rules/
│   │   ├── trigger_rules.py        # Event alerts (moves, reversals, stale data, heartbeat)
│   │   └── recommendation_rules.py # Technical scoring → buy/hold/sell signals
│   ├── ml/
│   │   ├── model.py                # Shared n-gram encoder & PyTorch MLP definition
│   │   ├── classifier.py           # Thread-safe inference singleton
│   │   ├── router.py               # ML + regex intent router
│   │   ├── dataset_gen.py          # Stratified train/test dataset generator
│   │   └── train.py                # Model training & regex baseline benchmark
│   ├── llm/
│   │   ├── client.py               # Pooled Ollama HTTP client + meta-commentary cleanup
│   │   └── prompts.py              # Full bilingual (zh/en) prompt builders
│   ├── agent/
│   │   ├── event_agent.py          # Single-turn Q&A and monitor summary agent
│   │   ├── planner.py              # Subtask planner
│   │   ├── executor.py             # Topological DAG executor
│   │   ├── critic.py               # Rule + LLM fact-checker
│   │   └── orchestrator.py         # 3-layer agent controller
│   ├── monitor/
│   │   ├── poller.py               # Concurrent poller + TTL snapshot cache
│   │   ├── notifier.py             # Console + Windows toast notifications
│   │   └── loop.py                 # Single-shot inspection & continuous monitor loop
│   ├── api/
│   │   ├── schemas.py              # FastAPI Pydantic request schemas
│   │   ├── process_manager.py      # Thread-safe monitor subprocess manager
│   │   ├── server.py               # REST + smart WebSocket FastAPI app
│   │   └── runner.py               # Uvicorn launcher
│   └── cli.py                      # Unified argparse CLI
└── tests/                          # Unit & integration test suite
```

---

## Quickstart

### 1. Prerequisites

- Python 3.10+ (or `uv`)
- [Ollama](https://ollama.com) running locally with a model pulled:

```bash
ollama pull qwen2.5:14b
ollama serve
```

### 2. Install

```bash
# Using uv (recommended)
uv venv
uv pip install -e ".[all]"

# Or standard pip
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[all]"
```

### 3. Train the Intent Classifier (optional — regex fallback works out of the box)

```bash
python main.py train-intent
```

### 4. Run

```bash
# Web dashboard (opens http://127.0.0.1:8765)
python web_main.py

# Or via installed CLI entry points
fundpilot dashboard
fundpilot ask "VUAG和CSP1重叠高吗？"
fundpilot agent "帮我全面分析一下组合集中度和今天走势"
fundpilot recommend
fundpilot overlap
fundpilot compare VUAG CSP1
fundpilot portfolio
fundpilot chart VUAG 3mo
fundpilot monitor
fundpilot loop
```

### 5. Run Tests

```bash
pytest
```

---

## Configuration

- **Watchlist**: edit `data/watchlist.json` (hot-reloaded on every monitor cycle).
- **Monitor thresholds**: create `data/monitor_settings.json` to override `MonitorSettings` defaults (`poll_interval_seconds`, `ai_cooldown_minutes`, `heartbeat_minutes`, `daily_move_alert_pct`, `daily_move_strong_pct`, `reversal_pct`, `stale_data_minutes`, `poll_max_workers`, `snapshot_ttl_seconds`).
- **Environment variables**:
  - `OLLAMA_BASE_URL` (default `http://localhost:11434`)
  - `OLLAMA_MODEL` (default `qwen2.5:14b`)
  - `OLLAMA_TIMEOUT` (optional float seconds)
  - `FUNDPILOT_LOG_LEVEL` (default `INFO`)
  - `FUNDPILOT_HOME` (optional project root override)

## License

MIT
