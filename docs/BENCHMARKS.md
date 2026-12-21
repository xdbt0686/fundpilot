# FundPilot Benchmarks & Ablation Reports

## M2 — Financial Hybrid RAG Retrieval Ablation

- **Evaluated at (UTC)**: `2026-12-21T10:55:05+00:00`
- **Environment**: Python `3.13.0` on `Windows-11-10.0.26300-SP0`
- **Embedder**: `hashing-384` (`cpu`, dim=384)
- **Reranker**: `lexical-overlap-reranker` (`cpu`)
- **Corpus**: 20 documents → 22 chunks | **Queries**: 40 bilingual queries

| Retrieval Mode | Precision@1 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `bm25` | 82.5% | 92.5% | 0.8750 | 0.07 | 0.12 |
| `dense` | 70.0% | 85.0% | 0.7571 | 0.16 | 0.19 |
| `hybrid` | 72.5% | 90.0% | 0.7967 | 0.16 | 0.25 |
| `hybrid_rerank` | 85.0% | 90.0% | 0.8708 | 0.89 | 1.38 |
