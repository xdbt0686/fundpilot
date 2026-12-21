# FundPilot Design Tradeoffs & Failure Log

> Real architectural tradeoffs, root-cause bug postmortems, and engineering decisions made while evolving FundPilot from a local script into a production-structured AI system.

---

## 1. Why Self-Built Kahn DAG Orchestrator Instead of Heavy Black-Box Frameworks?

- **Context**: Many AI portfolio projects wrap LangChain/CrewAI chains where debugging retries, partial caching, and exact tool telemetry becomes opaque.
- **Decision**: Built a lightweight 3-layer `Planner → Parallel DAG Executor → Two-Stage Critic` in ~400 lines of typed Python (`src/fundpilot/agent/`).
- **Benefits**:
  - Deterministic Kahn topological layering lets independent tools (`poll`, `overlap`, `news_rag`, `portfolio`) run in parallel via `ThreadPoolExecutor` while keeping `synthesize` strictly ordered last.
  - Critic retry loops cache completed tool outputs (`_results_map`), avoiding redundant network/yfinance calls and re-running synthesis only.
  - Emits structured SSE trace events directly to the UI without third-party callback glue.

---

## 2. Fixing Real Production Bugs Found During v2.0 Audit

### 2.1 Mixed Naive vs. Timezone-Aware Timestamps Silently Breaking Trigger Rules
- **Failure**: `core/utils.py` emitted UTC-aware ISO timestamps (`+00:00`), whereas `price_provider.py` and `price_poller.py` emitted naive local `datetime.now().isoformat()`. Subtracting them inside `trigger_rules.py` raised `TypeError`, which was swallowed by `except Exception: return None`, silently disabling stale-data and heartbeat checks.
- **Fix**: Centralized `utc_now_iso()`, `parse_iso_utc()`, and `minutes_between()` in `config.py` so every timestamp is normalized to UTC-aware `datetime` before arithmetic. Added regression tests for mixed naive/aware inputs.

### 2.2 UK UCITS ETF K-Line Charts Failing on Yahoo Finance
- **Failure**: `/api/history/{ticker}` called `yf.Ticker(ticker)` directly, bypassing symbol resolution (`VUAG → VUAG.L`, `HMWS → HMWO.L`), so clicking any London-listed ETF row returned empty bars.
- **Fix**: Unified symbol resolution (`resolve_symbol()`) and OHLCV extraction (`fetch_ohlcv_bars()`) in `src/fundpilot/data/price_provider.py`, shared by polling, REST history, and static charts.

### 2.3 Regex Baseline Benchmark Accidentally Evaluating the ML Model
- **Failure**: The original `train_intent_classifier.py` evaluated its "regex baseline" by calling `classify_intent()`, which loaded the trained PyTorch model first instead of calling pure regex matching.
- **Fix**: Explicitly call `rule_based_intent()` inside `src/fundpilot/ml/train.py` and use stratified train/test splits in `dataset_gen.py`.

---

## 3. Dual-Backend Hybrid RAG & 8 GB VRAM Budget (RTX 4060 Laptop)

- **Constraint**: Running local Ollama (`qwen2.5:14b` / `7b`) alongside dense neural embeddings and a Cross-Encoder reranker on an 8 GB VRAM GPU risks CUDA OOM if all models stay resident in FP32.
- **Decision**:
  1. Implemented a clean dual-backend interface (`BaseEmbedder`, `BaseReranker`): neural `SentenceTransformerEmbedder` / `CrossEncoderReranker` run in **CUDA FP16** with lazy loading and explicit `unload()` (`torch.cuda.empty_cache()`), while `HashingDenseEmbedder` / `LexicalOverlapReranker` provide a zero-download deterministic CPU fallback for offline tests and CI.
  2. Built a financial bilingual tokenizer (`bm25.py`) that preserves exact tickers/metrics (`BP.L`, `BTC-USD`, `0.07%`) while generating Chinese unigrams+bigrams so BM25 complements dense embeddings via Reciprocal Rank Fusion (RRF).
  3. Added `SemanticCache` sharing the same embedder (scoped by `mode:lang` with TTL) to eliminate redundant LLM calls on repeated/paraphrased queries.
  4. Extended Critic's deterministic rule layer with `check_citations()` to catch fabricated `[n]` citation numbers before returning answers to the user.

### 3.1 Real GPU Evaluation Postmortem: Double-Sigmoid Bug Breaking OOD Abstention
- **Failure**: On the first live RTX 4060 GPU evaluation (`sentence-transformers 6.3` + `BAAI/bge-reranker-base`), in-domain retrieval reached **95.0% Precision@1 / 97.5% Recall@5**, yet **OOD abstention accuracy dropped to 0.0%**.
- **Root Cause**: `CrossEncoder.predict()` already applies `Sigmoid` internally to produce `[0, 1]` probabilities; applying a second `_sigmoid()` inside `HybridRetriever` mapped near-zero irrelevant scores (`0.001`) up to `~0.50`, exceeding the `0.25` abstention threshold on every single out-of-domain query.
- **Fix**: Explicitly pass `activation_fn=torch.nn.Sigmoid()` inside `CrossEncoderReranker.score()` and remove the redundant second sigmoid in `HybridRetriever`, proving why live GPU evaluation catches bugs that mocked unit tests cannot.

---

## 4. RTX 4060 CUDA Monte Carlo: Mixed-Precision & Chunked VRAM Design (M3)

- **Problem**: Simulating 100,000 correlated paths × 252 trading days × 10 assets creates a `(100_000, 252, 10)` shock tensor (~1.0 GB in FP32 before intermediate allocations). Naively running `cumprod` on GPU risks both precision drift and OOM spikes alongside Ollama on an 8 GB VRAM GPU.
- **Engineering Choices**:
  1. **Chunked GPU Batching (`chunk_size=50_000`) + Explicit `torch.cuda.empty_cache()`**: Caps peak VRAM at **1,690.8 MB (FP16)** / **2,171.4 MB (FP32)** for 100k paths, leaving comfortable headroom on RTX 4060 (8 GB).
  2. **Mixed-Precision Split**: Generate correlated Cholesky shocks (`z @ L^T + drift`) in **FP16**, then cast to **FP32** and accumulate wealth in **log-space (`cumsum(log1p(...))` → `exp`)** instead of raw `cumprod`. This achieves **64.8x speedup** over NumPy CPU (`3870 ms → 59.7 ms`) while keeping 100k-path VaR(95%) numerical discrepancy at just **0.14 pp**.
  3. **End-to-End GPU Simplex Sampling**: Efficient Frontier weights are sampled directly on GPU via Dirichlet `-log(U) / sum` without host-to-device copy overhead (`7.83 ms → 0.88 ms`, **8.9x speedup**).
  4. **`torch.profiler` Findings**: Kernel profiling confirms compute is dominated by `ampere_sgemm` (`aten::mm`, 6.25 ms), `aten::add` (5.10 ms), and `expm1` (4.50 ms), with minimal Python/CPU dispatch overhead (< 0.25 ms).

### 4.1 Upgrading Naive Normal GBM to Institutional GARCH(1,1) + Multivariate Student-t
- **Financial Limitation of Normal GBM**: Standard Gaussian GBM assumes constant volatility and zero tail dependence, which systematically underestimates 95% CVaR and 99% VaR during regime shifts (e.g., 2020 liquidity shock, 2022 rate-hike selloff) and lets recent momentum outliers distort expected return drift.
- **Model & GPU Engineering Choices**:
  1. **Calibrated Dynamics (`risk_models.py`)**: Shrink sample mean returns toward a 7% annualized prior (Bayes-Stein style), apply diagonal-target covariance shrinkage, estimate per-asset stationary GARCH(1,1) $(\omega, \alpha, \beta)$ via variance-targeted quasi-log-likelihood initialized at RiskMetrics EWMA variance, and calibrate shared Student-t degrees of freedom $\nu \in [4.5, 25]$ from sample excess kurtosis.
  2. **2D State-Recursion Memory Design**: Unlike 3D `(paths, days, assets)` GBM buffers, GARCH(1,1) is sequentially dependent across days (`h_t = omega + alpha * eps_{t-1}^2 + beta * h_{t-1}`). Keeping only active 2D `(chunk, N)` GPU state tensors (`h`, `cum_log_asset`, `log_wealth`, `running_peak`) eliminates the 3D tensor entirely and cuts 100k-path peak VRAM from **1,690.8 MB** down to **216.7 MB** (~7.8x lower VRAM, **16.4x FP16 speedup** over NumPy CPU) while sharing a per-step Gamma/chi-square scaling factor across assets to capture synchronous crash tail dependence.
  3. **Risk Decomposition & Crisis Stress Tests**: Monte Carlo alone answers "how bad could it get", not "who causes it". Pairing simulation with exact **Euler Volatility Risk Contribution** ($\sum \text{RC}_i = 100\%$), **Monte Carlo Tail CVaR Attribution** (asset loss shares inside the worst 5% paths), and 4 deterministic **macro crisis stress tests** turns the risk modal into an actionable portfolio diagnostics tool.

---

## 5. Decoupling Workers & Multi-Instance WebSocket via EventBus (M4)

- **Problem**: Coupling WebSocket pushes to polling a local JSON file (`last_snapshot.json`) breaks horizontal scaling across container replicas and introduces up to 3 s push latency.
- **Decision**: Introduced `BaseEventBus` (`src/fundpilot/infra/event_bus.py`) with two drop-in implementations:
  - `RedisEventBus` (`redis.asyncio` Pub/Sub + `SETEX` snapshot cache) when `FUNDPILOT_REDIS_URL` is provided in Docker Compose / production;
  - `InMemoryEventBus` (`asyncio.Queue` fan-out) as a zero-config local fallback so developers can run `python web_main.py` without standing up Redis.
- **Resilience**: Added `poll_with_backoff()` exponential retry in the monitoring worker and separated `api` and `worker` containers in `docker-compose.yml` sharing PostgreSQL and Redis.

---

## 6. Evolving from v2 Static Workflow to v3 Autonomous StateGraph Agent (M5)

- **Why v2 Was Still a Workflow, Not a True Agent**: In v2 (`Planner → Kahn DAG → Critic`), planning happened once upfront. If a tool failed validation, `news_rag` returned `low_confidence`, or Critic detected missing evidence, the system could only rewrite synthesis text — it could not dynamically re-plan or invoke new tools based on observations.
- **v3 Self-Built `StateGraph` Runtime (`src/fundpilot/agent/runtime.py`)**:
  1. **Unified Provider + Declarative Pydantic `ToolRegistry`**: Replaced 135 lines of `if tool == ...` branching with typed Pydantic schemas exported as standard OpenAI Function Calling JSON schemas (with automatic JSON fallback for local models that reject `tools`). Validation errors return structured `retry_hint`s so the agent self-corrects on the next turn.
  2. **Observation-Driven Replanning & Evidence-Loop Critic**: Critic defects are injected back into `AgentState` so the Reasoning node can invoke additional verification tools rather than hallucinating rewrites. Hard guardrails (`max_steps`, `max_tokens_budget`, canonical duplicate-call loop breaker, and bilingual RAG prompt-injection redaction) prevent runaway trajectories.
  3. **Durable DB Checkpointer + HITL Approval Gate**: Every step persists `AgentThread`, `AgentCheckpoint`, and `AgentSpanRecord` rows. State-mutating tools (`update_focus_tickers`, `update_alert_threshold`, `save_rebalance_plan`) automatically transition the thread to `waiting_approval` and resume cleanly from SQLite/PostgreSQL only after explicit user `approve` (with optional argument edits) or `reject`.
  4. **Real Quant Bug Caught in Unit Testing — Convex Risk Parity (Spinu/Roncalli CCD)**: An initial multiplicative Risk Parity iteration diverged when testing a portfolio containing negatively correlated hedging bonds (`TLT`) because negative marginal risk contributions were clipped near zero. Replacing it with exact **Spinu/Roncalli Cyclical Coordinate Descent** ($\Sigma_{ii} x_i^2 + b_i x_i - 1/n = 0$) guarantees a unique positive root and global convergence regardless of negative correlations.
  5. **Dual-Layer Memory**: Combines sliding-window short-term thread compression (strictly preserving `assistant(tool_calls)` ↔ `tool` message pairing) with persistent long-term investor profile/preference extraction and hybrid semantic+lexical recall across threads.

---

## 7. Frontier Public Benchmark Audit & Real Bugs Caught (FinanceBench, BEIR FiQA, BFCL v3, HaluBench & 1,003-Day OOS VaR)

Replacing small synthetic/mocked metrics with unmodified public benchmarks and strict out-of-sample market backtests immediately uncovered four genuine engineering & econometric issues:

1. **GARCH(1,1) Time-Indexing Lookahead Bug Squashing Student-t Tail Estimation (`risk_models.py`)**:
   - **Failure**: `_estimate_garch_alpha_beta()` originally updated `h = omega + alpha * r_t^2 + beta * h` *before* storing `h_series[t]` and evaluating QML likelihood. Including same-day `r_t^2` inside the denominator bounded standardized residuals $|\tilde{z}_t| < 1/\sqrt{\alpha}$, squashing synthetic Student-t($\nu=6$) tails into $\hat{\nu}=25$ and failing out-of-sample VaR(99%) calibration (22 breaches, Kupiec `p=0.0010`, Basel Yellow).
   - **Fix**: Enforced strict $\mathcal{F}_{t-1}$ conditioning (record `h_t` and evaluate likelihood before updating to `h_{t+1}`) and upgraded $\nu$ estimation from 4th-moment excess kurtosis to exact standardized Student-t MLE.
   - **Verified Impact**: Synthetic $\nu=6.0$ recovery improved to $\hat{\nu}=5.5$ ($\hat{\alpha}=0.09, \hat{\beta}=0.87$). Across **1,003 real OOS trading days** (`SPY, QQQ, IWM, TLT, GLD`, `2022–2026`), GARCH-t now **passes all four Kupiec POF & Christoffersen CC tests** (`VaR99` breaches `21 → 15`, Kupiec `p=0.0024 → 0.1417`, CC `p=0.0076 → 0.1589`, **Basel Yellow → Green**, **+8.9% OOS Pinball Loss reduction**).
2. **Financial QA Scorer False Positives (`public_benchmark.py`)**:
   - **Failure**: A naive bag-of-numbers scorer with loose `×1000` scaling matched calendar years (`FY2018`) inside verbose answers against monetary targets (`$2,018 million`), inflating 7B FinanceBench accuracy from `26.7%` to `43.3%`.
   - **Fix**: Built a strict typed quantity extractor that strips explicit/bare fiscal years & citations, normalizes explicit units (`$2.018B == $2,018M`, while rejecting `$2.018M != $2,018M`), separates `%` / ratios / currency, and checks directional polarity.
3. **Cross-Lingual Embedding Bottleneck Exposed by BEIR FiQA-2018 (57,638 Docs)**:
   - On pure English FiQA-2018, the Chinese-optimized `BAAI/bge-small-zh-v1.5` dense retriever alone scored `NDCG@10 = 0.0609` vs BM25 `0.2140`. Combining BM25 + dense + Cross-Encoder (`hybrid_rerank`) lifted performance to **`NDCG@10 = 0.2910` (+36.0% over BM25)** and **`MRR@10 = 0.3658` (+49.5%)**, while Cross-Domain OOD detection (`FiQA` vs `DROP/PubMedQA`) reached **`AUROC = 0.9369`**. This empirically validates switching to multilingual `bge-m3` when targeting English-heavy corpora.
4. **7B Local LLM Ceilings on Multi-Step Finance & LLM-as-a-Judge (`qwen2.5:7b`)**:
   - On `BFCL v3`, local `qwen2.5:7b` achieved strong **`76.3%` overall exact AST match** (`93.8%` parallel tool selection, `93.3%` irrelevance abstention). However, on `HaluBench (FinanceBench split)`, the 7B Critic showed **`72.5%` hallucination recall** but high false-positive strictness (`49.1%` precision, `F1 = 0.5859`), and on FinanceBench QA (`26.7%` v2 vs `23.3%` v3), 7B query rewriting occasionally dropped ticker/year anchors. This justifies FundPilot's multi-provider abstraction (`Ollama` for privacy vs `DeepSeek-V3 / OpenAI` for complex multi-hop financial reasoning and judging).
