# FundPilot Benchmarks & Ablation Reports

## M2 — Financial Hybrid RAG Retrieval & Abstention Ablation

- **Evaluated at (UTC)**: `2026-12-21T11:11:46+00:00`
- **Environment**: Python `3.13.0` on `Windows-11-10.0.26300-SP0`
- **Accelerator**: `NVIDIA GeForce RTX 4060 Laptop GPU` (Peak VRAM: `669.3 MB`)
- **Vector Store**: `faiss` | **Embedder**: `BAAI/bge-small-zh-v1.5` (`cuda`, dim=512)
- **Reranker**: `BAAI/bge-reranker-base` (`cuda`)
- **Corpus**: 20 documents → 22 chunks | **In-Domain Queries**: 40 | **OOD Abstention Queries**: 10

### Retrieval Ablation (40 Bilingual Financial Queries)

| Retrieval Mode | Precision@1 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `bm25` | 82.5% | 92.5% | 0.8750 | 0.10 | 0.16 |
| `dense` | 82.5% | 95.0% | 0.8812 | 3.71 | 6.77 |
| `hybrid` | 77.5% | 92.5% | 0.8417 | 3.38 | 4.57 |
| `hybrid_rerank` | 100.0% | 100.0% | 1.0000 | 48.31 | 54.55 |

### Out-of-Domain Abstention Guardrail

- **Calibrated Rerank Threshold**: `0.25`
- **OOD Abstention Accuracy** (10 unanswerable queries correctly flagged `low_confidence`): **100.0%**
- **In-Domain Acceptance Rate** (40 answerable queries passing threshold): **97.5%**

### Vector Store Scaling Benchmark (10,000 vectors × 512d, 50 queries)

| Backend | Avg Top-10 Latency (ms) | P95 Latency (ms) | Speedup vs NumPy |
|---|---:|---:|---:|
| `NumpyVectorStore` (BLAS) | 2.162 | 3.013 | 1.00x |
| `FaissVectorStore` (`IndexFlatIP`) | 0.828 | 1.635 | **2.61x** |

## M3.1 — CUDA Monte Carlo Portfolio Risk & `torch.profiler` Benchmark

- **Evaluated at (UTC)**: `2026-12-21T16:25:14+00:00`
- **Environment**: Python `3.13.0` · PyTorch `2.14.1+cu126` · GPU: `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Workload**: 10 correlated assets × 252 trading days (Cholesky GBM + Pathwise Max-Drawdown, avg of 3 trials after warm-up)

### Multi-Scale Throughput & Speedup (CPU NumPy vs RTX CUDA)

| Paths | NumPy CPU (ms) | CUDA FP32 (ms) | FP32 Speedup | FP32 Peak VRAM | CUDA FP16 (ms) | FP16 Speedup | FP16 Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 478.30 | 7.69 | **62.2x** | 306.1 MB | 9.34 | **51.2x** | 296.5 MB |
| 50,000 | 2473.68 | 128.16 | **19.3x** | 1498.1 MB | 48.05 | **51.5x** | 1450.1 MB |
| 100,000 | 4812.94 | 166.91 | **28.8x** | 2171.4 MB | 73.27 | **65.7x** | 1690.8 MB |

### Numerical Parity Verification (100,000 paths)

- **NumPy CPU**: Expected Return `16.14%`, VaR(95%) `25.6%`
- **CUDA FP32**: Expected Return `16.23%`, VaR(95%) `25.09%` (|ΔVaR| = `0.51 pp`)
- **CUDA FP16**: Expected Return `16.07%`, VaR(95%) `25.46%` (|ΔVaR| = `0.14 pp`)

### Institutional Model: GARCH(1,1) + Multivariate Student-t (`ν=5.5`) Throughput & VRAM

| Paths | NumPy CPU (ms) | CUDA FP32 (ms) | FP32 Speedup | FP32 Peak VRAM | CUDA FP16 (ms) | FP16 Speedup | FP16 Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 511.45 | 140.41 | **3.6x** | 38.6 MB | 195.81 | **2.6x** | 38.6 MB |
| 50,000 | 2784.61 | 225.02 | **12.4x** | 156.7 MB | 164.84 | **16.9x** | 156.7 MB |
| 100,000 | 5417.22 | 405.10 | **13.4x** | 217.7 MB | 330.58 | **16.4x** | 216.7 MB |

### Fat-Tail Risk Gap: Normal GBM vs. GARCH(1,1) + Student-t (`ν=5.5`, 100k paths × 252d)

| Risk Metric | Normal GBM | GARCH(1,1) + Student-t | Underestimation Gap |
|---|---:|---:|---:|
| VaR (95%) | 25.60% | 25.10% | -0.50 pp |
| **CVaR / ES (95%)** | 32.56% | **33.09%** | **+0.53 pp** |
| **VaR (99%)** | 36.96% | **38.12%** | **+1.17 pp** |
| P95 Max Drawdown | -37.10% | -37.76% | -0.66 pp |

### Efficient Frontier Search (50,000 Long-Only Portfolios)

- **NumPy CPU**: `6.35 ms` → **RTX CUDA**: `1.05 ms` (**6.0x speedup**)

### `torch.profiler` Top CUDA Operators (50,000 paths × 252d, FP32)

| Operator | Calls | Self CUDA (ms) | Self CPU (ms) |
|---|---:|---:|---:|
| `aten::mm` | 1 | 133.342 | 0.286 |
| `ampere_sgemm_64x64_tn` | 12 | 133.178 | 0.000 |
| `aten::normal_` | 1 | 104.159 | 0.174 |
| `_ZN2at6native54_GLOBAL__N__9dd51990_21_DistributionNormal_cu_0c5b6e8543distribution_elementwise_grid_stride_kernelIfLi4EZNS0_9templates4cuda20normal_and_transformIffPNS_17CUDAGeneratorImplEZZZNS4_13normal_kernelIS7_EEvRKNS_10TensorBaseEddT_ENKUlvE_clEvENKUlvE0_clEvEUlfE_EEvRNS_18TensorIteratorBaseET1_T2_EUlP24curandStatePhilox4_32_10E0_ZNS1_27distribution_nullary_kernelIff6float4S7_SM_SF_EEvSH_SJ_RKT3_T4_EUlifE_EEvxNS_15PhiloxCudaStateESI_SJ_` | 1 | 104.159 | 0.000 |
| `aten::add` | 1 | 69.670 | 0.037 |
| `_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastINS0_15CUDAFunctor_addIfEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_` | 1 | 69.670 | 0.000 |
| `aten::expm1` | 1 | 6.903 | 0.014 |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_17expm1_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvENKUlvE0_clEvEUlfE_St5arrayIPcLy2EELb0EEEviT0_T1_` | 1 | 6.903 | 0.000 |

## M3.2 — Intent Router Algorithm Evolution (v1 → v2 → v3)

- **Evaluated at (UTC)**: `2026-12-21T15:26:51+00:00`
- **Stratified Split**: Train=327 · Test=62 · OOD=10

| Model Generation | Test Accuracy | Macro-F1 | OOD Detection | Single-Query P99 (ms) |
|---|---:|---:|---:|---:|
| v1: Regex Baseline | **80.7%** | 0.8098 | N/A | 0.161 |
| v2: Char n-gram MLP | **85.5%** | 0.8611 | 20.0% | 0.712 |
| v3: Semantic AMP + OOD [BAAI/bge-small-zh-v1.5 (cuda)] | **95.2%** | 0.9508 | 70.0% | 5.722 |

## M4 — 3-Layer Agent Guardrail & DAG Concurrency Evaluation

- **Evaluated at (UTC)**: `2026-12-21T15:33:41+00:00`
- **Stress Benchmark**: 20 adversarial cases (10 bilingual direction contradictions + 10 fabricated `[n]` RAG citations)

### Hallucination & Citation Grounding Ablation

| Architecture | Residual Error Rate | Direction Contradiction Interception | Fabricated Citation Interception | Avg Retries |
|---|---:|---:|---:|---:|
| Single-Turn LLM (No Critic) | 100.0% | 0.0% | 0.0% | 0.00 |
| **3-Layer Orchestrator (+Rule & Citation Critic)** | **0.0%** | **100.0%** | **100.0%** | 1.00 |

### Kahn DAG Layer Parallelism (4 Independent Subtasks)

- **Serial (`max_workers=1`)**: `325.2 ms` → **Parallel (`max_workers=4`)**: `81.5 ms` (**3.99x speedup**)

## M5 — Offline Deterministic Runtime Verification Harness (Scripted Mock CI)

> **Scope Note**: Uses deterministic scripted mock LLM responses (`_ScriptedProvider`) for offline CI control-flow regression testing only (not a live LLM benchmark). See **Public Benchmarks** sections below for live unmodified `qwen2.5:7b` evaluations on FinanceBench, BFCL v3, BEIR FiQA-2018, and HaluBench.

- **Verified at (UTC)**: `2026-12-21T23:00:49+00:00`
- **Control-Flow Suite**: 25 deterministic runtime invariant cases (5 categories × 5 cases)

| Runtime Invariant Category | Cases | v2 Static DAG | v3 StateGraph Runtime |
|---|---:|---:|---:|
| Tool Validation Self-Correction | 5 | 0/5 | **5/5** |
| Low-Confidence RAG Query Rewrite | 5 | 0/5 | **5/5** |
| Critic-Triggered Extra Tool Replan | 5 | 0/5 | **5/5** |
| HITL Approval Gate & Checkpoint Safety | 5 | 0/5 | **5/5** |
| Prompt Injection Redaction & Loop Breaker | 5 | 3/5 | **5/5** |
| **Total Deterministic Invariants** | **25** | **3/25** | **25/25** |

## M3.3 — Institutional Out-of-Sample VaR Backtest (Kupiec POF & Christoffersen CC)

- **Evaluated at (UTC)**: `2026-12-21T23:52:13+00:00`
- **Real Market Portfolio (Equal-Weight)**: `SPY, QQQ, IWM, TLT, GLD`
- **Walk-Forward Out-of-Sample Window**: `2022-12-21` → `2026-12-21` (**1003 OOS trading days**, rolling `250d` calibration window, zero lookahead)

### Out-of-Sample 95% & 99% VaR Statistical Calibration

| Model & Confidence | Breaches (Target) | Breach Rate | Kupiec POF p-val (>0.05 pass) | Christoffersen CC p-val (>0.05 pass) | Quantile Pinball Loss (bps) | Basel Zone |
|---|---:|---:|---:|---:|---:|---|
| Normal GBM — VaR(95%) | 46 (50.2) | 4.59% | 0.5423 | 0.8278 | 9.732 | — |
| **GARCH(1,1)+Student-t — VaR(95%)** | **61 (50.2)** | **6.08%** | **0.1279** | **0.0678** | **9.556** (+1.8%) | — |
| Normal GBM — VaR(99%) | 21 (10.0) | 2.09% | 0.0024 | 0.0076 | 3.145 | Yellow |
| **GARCH(1,1)+Student-t — VaR(99%)** | **15 (10.0)** | **1.50%** | **0.1417** | **0.1589** | **2.866** (+8.9%) | **Green** |

## Public Benchmarks — External Unmodified Datasets (Live RTX 4060 + Real Ollama LLM)

- **Evaluated at (UTC)**: `2026-12-21T23:46:00+00:00`
- **Live LLM**: Real local Ollama `qwen2.5:7b` (`temperature=0.0`, ZERO mocked LLM responses)
- **RAG Accelerator**: `BAAI/bge-small-zh-v1.5` (`cuda`) + `BAAI/bge-reranker-base` + `faiss`

### 1. PatronusAI FinanceBench — Full 150-Question SEC 10-K/10-Q Hybrid RAG Retrieval Ablation

- **Corpus**: All 150 SEC filing evidence documents → `692` chunks (unmodified HuggingFace `PatronusAI/financebench`)

| Retrieval Mode | Precision@1 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `bm25` | 25.3% | 52.0% | 0.3609 | 1.59 | 3.79 |
| `dense` | 27.3% | 54.0% | 0.3739 | 4.81 | 6.09 |
| `hybrid` | 30.0% | 58.7% | 0.3991 | 6.73 | 11.23 |
| `hybrid_rerank` | 53.3% | 76.7% | 0.6327 | 125.45 | 100.95 |

### 2. PatronusAI FinanceBench — Live `qwen2.5:7b` End-to-End QA (`PatronusAI/financebench[0:30]`, Strict Typed Scorer)

- **Fairness**: Identical real model (`qwen2.5:7b`, `temp=0.0`), identical FinanceBench SEC corpus & `hybrid_rerank` retriever, strict typed numerical/unit/year/sign scorer (`±1.5%` tolerance, calendar years stripped to prevent false positives like `FY2018` matching `$2,018M`).

| System Architecture | Strict Accuracy | Correct / Total | Avg Steps | Avg Tokens | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Baseline: `qwen2.5:7b` (No RAG / No Tools) | 16.7% | 5/30 | 1.00 | 98.3 | 827 |
| **v2 Static Single-Shot Hybrid RAG** | **26.7%** | **8/30** | 1.00 | 1918.5 | 4202 |
| v3 Autonomous StateGraph Agent | 23.3% | 7/30 | 2.00 | 2988.3 | 6554 |

### 3. Berkeley Function Calling Leaderboard v3 (BFCL v3) — Live `qwen2.5:7b` Tool Calling (76 Public Tasks)

- **Evaluation**: FundPilot `OpenAICompatibleProvider` native OpenAI `tools` schema dispatch against official BFCL v3 `possible_answer/` ground truth.

| BFCL v3 Official Split | Cases | Exact AST Match | Tool Selection Acc | Avg Latency (ms) |
|---|---:|---:|---:|---:|
| `live_multiple` | 30 | **63.3%** (19/30) | 86.7% | 1120 |
| `live_parallel` | 16 | **68.8%** (11/16) | 93.8% | 2080 |
| `live_irrelevance` | 30 | **93.3%** (28/30) | 93.3% | 3940 |
| **Overall BFCL v3 Live** | **76** | **76.3%** (58/76) | — | — |

## Public Benchmarks II — BEIR FiQA-2018, Cross-Domain OOD AUROC & HaluBench Critic

- **Evaluated at (UTC)**: `2026-12-21T23:54:26+00:00`

### 1. BEIR FiQA-2018 Financial Information Retrieval (57,638 Docs, 200 Official Test Queries)

- **Stack**: `BAAI/bge-small-zh-v1.5` (CUDA FP16) + `BAAI/bge-reranker-base` + `faiss` (unmodified `BeIR/fiqa` + `BeIR/fiqa-qrels/test.tsv`)

| Retrieval Mode | NDCG@10 | Recall@10 | MRR@10 | Precision@1 | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | **0.2140** | 29.1% | 0.2447 | 15.5% | 119.62 | 164.51 |
| `dense` | **0.0609** | 8.0% | 0.0866 | 5.5% | 126.94 | 150.56 |
| `hybrid` | **0.1448** | 22.1% | 0.1734 | 10.5% | 227.77 | 277.27 |
| `hybrid_rerank` | **0.2910** | 31.6% | 0.3658 | 30.5% | 306.41 | 328.81 |

### 2. Cross-Domain Public OOD Retrieval Abstention (over 57,638 FiQA Financial Docs)

- **In-Domain**: BeIR/fiqa (100 queries) · **Out-of-Domain**: DROP + PubMedQA (100 queries) · **Threshold**: `0.25`

| ROC-AUC (AUROC) | OOD Abstention Rate | In-Domain Acceptance | OOD Precision | OOD F1 |
|---:|---:|---:|---:|---:|
| **0.9369** | **96.0%** | 68.0% | 75.0% | **0.8421** |

### 3. PatronusAI HaluBench (FinanceBench Split) — Live `qwen2.5:7b` Critic Hallucination Detection

- **Dataset**: PatronusAI/HaluBench (FinanceBench split, 40 PASS + 40 FAIL) (`temperature=0.0`, real FundPilot `Critic`)

| Accuracy | Hallucination Precision | Hallucination Recall | Hallucination F1 | Confusion (TP/FP/TN/FN) | Avg Latency (ms) |
|---:|---:|---:|---:|---|---:|
| **48.8%** | 49.1% | 72.5% | **0.5859** | `29/30/10/11` | 2176 |
