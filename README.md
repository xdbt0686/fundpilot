# FundPilot

A local-first, industrial-grade **Autonomous Financial AI Agent & Quantitative Risk Platform** — combining a self-built **StateGraph Agent Runtime** (native Function Calling, Pydantic Tool Registry, durable DB Checkpointer, Human-in-the-Loop approval gates, dual-layer memory), **two-stage CUDA Hybrid RAG (BM25 + FAISS + BGE + Cross-Encoder)**, an **institutional CUDA Monte Carlo risk engine (Multivariate Student-t + GARCH(1,1) + Euler Attribution + Crisis Stress Tests + Convex Risk Parity)**, and read-only **Trading 212** portfolio sync.

> **Multi-provider LLM (Ollama / OpenAI / DeepSeek / vLLM) · Durable Pause/Resume HITL · Offline Testability · Reproducible RTX 4060 Benchmarks**

---

## Measured Highlights (Authoritative Public Benchmarks & Real RTX 4060 Hardware)

All metrics below are reproduced on **unmodified external public datasets** and **real multi-year market history** via [`evals/`](evals/) and logged in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) (ZERO mocked LLM benchmark claims):

| Subsystem & Public Benchmark | Baseline | Upgraded Implementation | Measured Real Result |
|---|---|---|---|
| **Out-of-Sample VaR Calibration** (`SPY/QQQ/IWM/TLT/GLD`, **1,003 OOS days**, `2022–2026`) | Normal GBM (`VaR99` **Basel Yellow**, 21 breaches, Kupiec `p=0.0024` ❌) | **Lag-Verified CCC-GARCH(1,1) + Student-t MLE** | **`VaR99` Basel Green** (15 breaches, Kupiec `p=0.1417` ✅, CC `p=0.1589` ✅) · **+8.9% OOS Pinball Loss** |
| **CUDA Monte Carlo — Cholesky GBM** (100k × 252d × 10 assets) | Single-threaded NumPy CPU (`4,812.9 ms`) | **PyTorch CUDA FP16/FP32 + log-space cumsum** | **73.3 ms (65.7x speedup)** · `1,691 MB` VRAM · `|ΔVaR| = 0.14 pp` |
| **CUDA Monte Carlo — Student-t GARCH(1,1)** (100k × 252d × 10 assets) | Single-threaded NumPy CPU (`5,417.2 ms`) | **2D GPU State Recursion + Shared Tail Scaling** | **330.6 ms (16.4x speedup)** · **`216.7 MB` VRAM (7.8x lower)** |
| **Public Financial RAG — `PatronusAI/financebench`** (Full **150** SEC 10-K/10-Q filings, 692 chunks) | BM25 (`25.3%` P@1 / `52.0%` R@5) | **BM25 + FAISS + CUDA BGE FP16 + Cross-Encoder** | **53.3% P@1 (+28.0 pp)** · **76.7% Recall@5 (+24.7 pp)** · **0.6327 MRR@5** |
| **Public Financial IR — `BEIR FiQA-2018`** (**57,638** real docs, 200 official test queries) | BM25 (`0.2140` NDCG@10 / `0.2447` MRR@10) | **Hybrid RRF + Cross-Encoder Rerank (FAISS CUDA)** | **0.2910 NDCG@10 (+36.0%)** · **0.3658 MRR@10 (+49.5%)** · **30.5% P@1** |
| **Public Cross-Domain OOD Abstention** (100 FiQA vs 100 DROP/PubMedQA over 57k docs) | Uncalibrated double-sigmoid | **Calibrated Cross-Encoder Probability Gate (`0.25`)** | **0.9369 AUROC** · **96.0% OOD Abstention** · **0.8421 OOD F1** |
| **Public Tool-Calling — `BFCL v3` Live** (**76** official tasks, real Ollama `qwen2.5:7b`) | — | **FundPilot `OpenAICompatibleProvider` Native Tools** | **76.3% Exact AST (58/76)** · `93.8%` parallel tool acc · `93.3%` irrelevance abstention |
| **Public Live QA & Critic** (`FinanceBench[0:30]` strict typed scorer + `HaluBench` 80 cases, `qwen2.5:7b`) | No-RAG `qwen2.5:7b` (`16.7%`) | **Hybrid RAG (`26.7%`, +10.0 pp) & Critic Judge** | HaluBench Critic: **72.5% Hallucination Recall** (`0.5859` F1) · documented 7B FP/arithmetic trade-offs |

---

## System Architecture (v3.0 Autonomous Agent)

```mermaid
flowchart TB
    subgraph Client["Zero-Build Modular Dashboard & CLI"]
        UI["frontend/ (index.html + styles.css + app.js)<br/>Autonomous v3 SSE · Multi-Thread Switcher · Span Waterfall · HITL Approval Card · Memory Drawer · TradingView K-Line · Risk & T212 Modals"]
        CLI["src/fundpilot/cli.py (argparse CLI)"]
    end

    subgraph API["FastAPI Service Layer (Rate-Limited + Optional Write Token)"]
        REST["REST API (/api/agent/run, /threads/*/resume, /memories, /quant/*, /broker/t212/*, /rag/*)"]
        SSE["SSE Streams (/api/agent/stream, /api/ask/stream)"]
        WS["Event-Driven WebSocket (/ws)"]
    end

    subgraph AgentCore["v3.0 Autonomous StateGraph Agent Runtime"]
        Runtime["agent/runtime.py (Reasoning ⇄ Parallel Tool Sandbox ⇄ Evidence-Loop Critic)"]
        Tools["agent/tools/ (Pydantic ToolRegistry · READ_ONLY vs REQUIRES_APPROVAL · Prompt-Injection Redaction)"]
        Mem["agent/memory.py (Sliding-Window Thread Compression + Long-Term Investor Profile Recall)"]
        Proactive["monitor/loop.py (Event-Driven Proactive Multi-Step Anomaly Investigator)"]
    end

    subgraph Algo["Hybrid RAG & Institutional CUDA Quant Engine"]
        RAG["rag/ (BM25 + FAISS + CUDA BGE FP16 + RRF + Cross-Encoder + SemanticCache + PDF Ingest)"]
        Quant["quant/ (Student-t GARCH(1,1) CUDA MC · Euler Vol/CVaR Attribution · 4 Crisis Stress Tests · Historical DCA Backtest · Spinu/Roncalli CCD Risk Parity)"]
        Router["ml/ (v1 Regex · v2 n-gram MLP · v3 BGE+AMP+OOD)"]
    end

    subgraph Platform["Storage, Messaging, Broker & Multi-LLM Layer"]
        LLM["llm/provider.py (Unified OpenAI-Compatible Provider: Ollama / OpenAI / DeepSeek / vLLM + Token Usage)"]
        DB["db/ (Async SQLAlchemy 2.0: Threads, Checkpoints, Spans, Memories, Rebalance Plans, Broker Holdings)"]
        Bus["infra/ (Redis Pub/Sub + Cache with In-Memory Fallback)"]
        Data["data/ (Unified Symbol Resolution · Concurrent yfinance · Read-Only Trading 212 Client)"]
    end

    UI <--> REST & SSE & WS
    CLI --> AgentCore & Algo & Data
    REST & SSE --> AgentCore & Algo & DB
    Runtime --> Tools & Mem & LLM & DB
    Tools --> Algo & Data
    Proactive --> Runtime & Bus
    WS <--> Bus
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

# Start local Ollama (or configure DeepSeek/OpenAI via FUNDPILOT_LLM_PROVIDER)
ollama pull qwen2.5:7b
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
python main.py dashboard                      # Web dashboard (Autonomous v3 + TradingView + CUDA Risk)
python main.py agent "分析 VUAG 和 XNAQ 风险"    # Multi-step agent analysis
python main.py ask "XDWD 的对手方风险是什么？"   # Router + Hybrid RAG Q&A
python main.py recommend                      # Technical scoring + AI signal report
python main.py overlap                        # ETF index-family overlap analysis
python main.py compare VUAG XNAQ              # Side-by-side ETF diff
python main.py monitor                        # Single monitoring cycle (persists to DB)
python main.py loop                           # Proactive monitoring loop (backoff + autonomous alerts)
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
python evals/agent_trajectory_eval.py --append-report
```

---

## Key Documentation

- **[`ROADMAP.md`](ROADMAP.md)** — Architecture blueprint, module dependency boundaries, completed M1–M5 specifications, and 16 hard engineering guardrails.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full measured GPU/CPU benchmarks, v2 vs v3 trajectory ablation, GARCH-t fat-tail gap, and `torch.profiler` kernel breakdown.
- **[`docs/DESIGN_TRADEOFFS.md`](docs/DESIGN_TRADEOFFS.md)** — Real production postmortems (UTC/naive timestamp bug, double-sigmoid OOD failure, 2D GARCH-t VRAM optimization, CCD convex Risk Parity fix, v2→v3 StateGraph architecture).

---

## Configuration (12-Factor Environment Variables)

| Variable | Default | Purpose |
|---|---|---|
| `FUNDPILOT_LLM_PROVIDER` | `ollama` | LLM provider: `ollama`, `openai`, `deepseek`, or `vllm` |
| `FUNDPILOT_LLM_BASE_URL` | *(auto from provider)* | Custom OpenAI-compatible `/v1` base URL |
| `FUNDPILOT_LLM_MODEL` | `OLLAMA_MODEL` (`qwen2.5:14b`) | Active chat & tool-calling model name |
| `FUNDPILOT_LLM_API_KEY` | *(empty for local Ollama)* | Bearer API key for OpenAI / DeepSeek / hosted vLLM |
| `FUNDPILOT_API_TOKEN` | *(empty = disabled locally)* | Optional write-protection token (`X-FundPilot-Token` / Bearer) |
| `FUNDPILOT_DATABASE_URL` | `sqlite+aiosqlite:///data/fundpilot.db` | Async SQLAlchemy DB URL (supports `postgresql+asyncpg://...`) |
| `FUNDPILOT_REDIS_URL` | *(unset → in-memory)* | Enables multi-instance Redis Pub/Sub & snapshot cache |
| `FUNDPILOT_RAG_BACKEND` | `auto` (`neural` / `light`) | Selects CUDA BGE/Reranker vs lightweight offline hashing backend |
| `TRADING212_ENV` | `demo` (`demo` / `live`) | Read-only Trading 212 environment (strictly `GET` only) |
| `TRADING212_API_KEY` / `TRADING212_API_SECRET` | *(empty)* | Read-only Trading 212 HTTP Basic Auth credentials (stored in gitignored `.env`) |

## License

MIT
