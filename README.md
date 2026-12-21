# FundPilot

A local-first, production-structured **AI Financial Monitoring & Quantitative Risk Agent** — combining a FastAPI/SSE/WebSocket backend, **two-stage CUDA Hybrid RAG (BM25 + FAISS + BGE + Cross-Encoder)**, a **64.8x CUDA-accelerated Monte Carlo portfolio risk engine**, and a self-verifying **3-layer DAG Agent** powered by local LLMs (Ollama).

> **Zero cloud API dependency · Full offline testability · Reproducible RTX 4060 GPU benchmarks**

---

## Measured Highlights (NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM)

All metrics below are reproduced by scripts under [`evals/`](evals/) and logged in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md):

| Subsystem | Baseline | Upgraded Implementation | Measured Improvement |
|---|---|---|---|
| **Financial Hybrid RAG** (40 bilingual queries) | BM25 / Dense (`82.5%` P@1) | **BM25 + FAISS + BGE-small-zh + BGE-Reranker (CUDA FP16)** | **100.0% P@1 (+17.5 pp)** · **100.0% Recall@5** · `48.3 ms` avg · `669 MB` peak VRAM |
| **OOD Abstention Guardrail** (10 unanswerable) | Uncalibrated double-sigmoid (`0%`) | Calibrated Cross-Encoder probability threshold (`0.25`) | **100.0% OOD abstention** · **97.5% in-domain acceptance** |
| **Vector Store Scaling** (10,000 × 512d) | NumPy BLAS (`2.162 ms`) | **FAISS `IndexFlatIP`** | **0.828 ms (2.61x speedup)** |
| **Monte Carlo VaR / CVaR / Max-DD** (100k paths × 252d × 10 assets) | NumPy CPU (`3,870.4 ms`) | **PyTorch CUDA FP16/FP32 Cholesky GBM + log-space cumsum** | **59.7 ms (64.8x speedup)** · `1,691 MB` VRAM · `|ΔVaR| = 0.14 pp` |
| **Efficient Frontier Search** (50k portfolios) | NumPy CPU (`7.83 ms`) | **GPU Dirichlet Simplex Sampling** | **0.88 ms (8.9x speedup)** |
| **Intent Router Evolution** (Train 327 / Test 62 / OOD 10) | v1 Regex (`80.7%`) → v2 n-gram MLP (`85.5%`) | **v3 BGE CUDA + PyTorch AMP Head + Entropy OOD** | **95.2% Acc (+14.5 pp)** · **0.9508 Macro-F1** · **70% OOD** · `5.7 ms` P99 |
| **3-Layer Agent Critic** (20 stress cases) | Single-Turn LLM (No Critic) | **Planner → Parallel Kahn DAG Executor → Rule + Citation Critic** | **100% direction & fabricated-citation interception** · **3.99x DAG parallelism** |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Zero-Build Modular Dashboard & CLI"]
        UI["frontend/ (index.html + styles.css + app.js)<br/>TradingView K-Line · Live SSE Trace · Focus Stars · Correlation Heatmap · Telemetry Modal"]
        CLI["src/fundpilot/cli.py (argparse CLI)"]
    end

    subgraph API["FastAPI Service Layer"]
        REST["REST API (/api/ask, /api/rag/*, /api/quant/*, /api/focus, /api/metrics)"]
        SSE["SSE Stream (/api/ask/stream)"]
        WS["Event-Driven WebSocket (/ws)"]
    end

    subgraph Intelligence["AI Agent, RAG & CUDA Quant Layer"]
        Router["ml/ (v1 Regex · v2 n-gram MLP · v3 BGE+AMP+OOD)"]
        Orch["agent/ (Planner → Parallel Kahn DAG Executor → Rule/Citation/LLM Critic)"]
        RAG["rag/ (BM25 + FAISS + CUDA BGE FP16 + RRF + Cross-Encoder + SemanticCache)"]
        Quant["quant/ (Empirical Correlation · RSI/MACD · CUDA Cholesky Monte Carlo · torch.profiler)"]
    end

    subgraph Platform["Storage, Messaging & Data Layer"]
        Data["data/ (Unified Symbol Resolution · Concurrent yfinance · PDF/Markdown/News Ingest)"]
        DB["db/ (Async SQLAlchemy 2.0: SQLite / PostgreSQL)"]
        Bus["infra/ (Redis Pub/Sub + Cache with In-Memory Fallback)"]
        LLM["llm/ (Pooled Ollama HTTP + SSE Streaming + Bilingual Prompts)"]
    end

    UI <--> REST & SSE & WS
    CLI --> Intelligence & Data
    REST & SSE --> Router & Orch & RAG & Quant & DB
    Orch --> RAG & Quant & Data & LLM
    WS <--> Bus
    Data --> DB & Bus
```

---

## Quickstart

### Option 1 — Local Development (`uv`, recommended)

```bash
git clone https://github.com/xdbt0686/fundpilot.git
cd fundpilot

uv venv
uv pip install -e ".[dev]"

# Optional: enable CUDA PyTorch + BGE Hybrid RAG + FAISS + PDF parsing
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install -e ".[rag]"

# Start local Ollama in another terminal
ollama pull qwen2.5:14b
ollama serve

# Launch dashboard at http://127.0.0.1:8765
python web_main.py
```

### Option 2 — Production Stack via Docker Compose (API + Worker + PostgreSQL + Redis)

```bash
docker compose up --build -d
# Open http://127.0.0.1:8765
```

### CLI Commands

```bash
python main.py dashboard                 # Web dashboard (TradingView + SSE + CUDA Risk)
python main.py agent "分析 VUAG 和 NVDA 风险" # 3-layer Planner -> DAG Executor -> Critic
python main.py ask "XDWD 的对手方风险是什么？" # Router + Hybrid RAG Q&A
python main.py recommend                 # Technical scoring + AI buy/hold/sell report
python main.py overlap                   # ETF index-family overlap analysis
python main.py compare VUAG CSP1         # Side-by-side ETF diff
python main.py portfolio                 # Portfolio composition & warnings
python main.py monitor                   # Single monitoring cycle (persists to DB)
python main.py loop                      # Continuous monitoring loop (with backoff)
python main.py train-intent              # Train v2 PyTorch n-gram intent classifier
```

---

## Reproducible Testing & Benchmarks

```bash
# Static lint & offline unit/integration test suite (no internet / Ollama required)
ruff check src tests evals main.py web_main.py run_monitor_loop.py run_monitor_once.py
pytest -v

# Reproduce benchmark reports in docs/BENCHMARKS.md
python evals/rag_eval.py --backend neural --write-report
python evals/cuda_benchmark.py --trials 3 --append-report
python evals/router_benchmark.py --backend neural --append-report
python evals/agent_eval.py --append-report
```

---

## Key Documentation

- **[`ROADMAP.md`](ROADMAP.md)** — Architecture blueprint, module dependency boundaries, M1–M4 specifications, and 14 hard engineering guardrails.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full measured GPU/CPU benchmarks, ablation tables, and `torch.profiler` kernel breakdown.
- **[`docs/DESIGN_TRADEOFFS.md`](docs/DESIGN_TRADEOFFS.md)** — Real production postmortems (mixed UTC/naive timestamp bug, double-sigmoid OOD failure, 8 GB VRAM mixed-precision design) and architecture decisions.

---

## Configuration (12-Factor Environment Variables)

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local or remote Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:14b` | Chat completion model name |
| `FUNDPILOT_DATABASE_URL` | `sqlite+aiosqlite:///data/fundpilot.db` | Async SQLAlchemy DB URL (supports `postgresql+asyncpg://...`) |
| `FUNDPILOT_REDIS_URL` | *(unset → in-memory)* | Enables multi-instance Redis Pub/Sub & snapshot cache |
| `FUNDPILOT_RAG_BACKEND` | `auto` (`neural` / `light`) | Selects CUDA BGE/Reranker vs lightweight offline hashing backend |
| `FUNDPILOT_EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | HuggingFace embedding model ID |
| `FUNDPILOT_RERANK_MODEL` | `BAAI/bge-reranker-base` | HuggingFace Cross-Encoder reranker model ID |
| `FUNDPILOT_LOG_LEVEL` | `INFO` | Structured logging verbosity |

## License

MIT
