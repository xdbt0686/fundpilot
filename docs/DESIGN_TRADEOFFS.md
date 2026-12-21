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
