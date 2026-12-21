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

- **Evaluated at (UTC)**: `2026-12-21T15:26:40+00:00`
- **Environment**: Python `3.13.0` · PyTorch `2.14.1+cu126` · GPU: `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Workload**: 10 correlated assets × 252 trading days (Cholesky GBM + Pathwise Max-Drawdown, avg of 3 trials after warm-up)

### Multi-Scale Throughput & Speedup (CPU NumPy vs RTX CUDA)

| Paths | NumPy CPU (ms) | CUDA FP32 (ms) | FP32 Speedup | FP32 Peak VRAM | CUDA FP16 (ms) | FP16 Speedup | FP16 Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 361.75 | 7.65 | **47.3x** | 306.1 MB | 9.06 | **40.0x** | 296.5 MB |
| 50,000 | 1843.40 | 123.06 | **15.0x** | 1498.1 MB | 45.29 | **40.7x** | 1450.1 MB |
| 100,000 | 3870.36 | 85.80 | **45.1x** | 2171.4 MB | 59.71 | **64.8x** | 1690.8 MB |

### Numerical Parity Verification (100,000 paths)

- **NumPy CPU**: Expected Return `16.14%`, VaR(95%) `25.6%`
- **CUDA FP32**: Expected Return `16.23%`, VaR(95%) `25.09%` (|ΔVaR| = `0.51 pp`)
- **CUDA FP16**: Expected Return `16.07%`, VaR(95%) `25.46%` (|ΔVaR| = `0.14 pp`)

### Efficient Frontier Search (50,000 Long-Only Portfolios)

- **NumPy CPU**: `7.83 ms` → **RTX CUDA**: `0.88 ms` (**8.9x speedup**)

### `torch.profiler` Top CUDA Operators (50,000 paths × 252d, FP32)

| Operator | Calls | Self CUDA (ms) | Self CPU (ms) |
|---|---:|---:|---:|
| `aten::mm` | 1 | 6.250 | 0.163 |
| `ampere_sgemm_64x64_tn` | 12 | 6.203 | 0.000 |
| `aten::add` | 1 | 5.098 | 0.031 |
| `_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastINS0_15CUDAFunctor_addIfEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_` | 1 | 5.098 | 0.000 |
| `aten::expm1` | 1 | 4.496 | 0.013 |
| `_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_17expm1_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE_clEvENKUlvE0_clEvEUlfE_St5arrayIPcLy2EELb0EEEviT0_T1_` | 1 | 4.496 | 0.000 |
| `aten::addmv_` | 1 | 2.918 | 0.025 |
| `_ZN8internal5gemvx6kernelIiiffffLb1ELb1ELb1ELb0ELi6ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKfES5_S3_IfEfEEENSt9enable_ifIXT5_EvE4typeET11_` | 1 | 2.918 | 0.000 |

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
