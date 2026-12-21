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
