"""Offline ablation & abstention benchmark for FundPilot Hybrid RAG.

Covers:
  1. 40 bilingual financial queries (BM25 vs Dense vs Hybrid RRF vs Hybrid+Rerank)
  2. 10 out-of-scope / unanswerable abstention queries (false-positive guard check)
  3. 10,000-vector FAISS vs NumPy retrieval throughput benchmark
  4. RTX CUDA peak VRAM telemetry when neural backend runs on GPU

Run:
    python evals/rag_eval.py --backend auto --write-report
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fundpilot.rag.chunker import SourceDocument  # noqa: E402
from fundpilot.rag.embedder import create_embedder  # noqa: E402
from fundpilot.rag.ingest import build_etf_profile_documents  # noqa: E402
from fundpilot.rag.reranker import create_reranker  # noqa: E402
from fundpilot.rag.retriever import HybridRetriever, RetrievalMode  # noqa: E402
from fundpilot.rag.vector_store import FaissVectorStore, NumpyVectorStore  # noqa: E402

MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


def _build_eval_news_docs() -> list[SourceDocument]:
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(days=1)).isoformat(timespec="seconds")
    mid = (now - timedelta(days=5)).isoformat(timespec="seconds")
    old = (now - timedelta(days=120)).isoformat(timespec="seconds")

    items = [
        (
            "news_nvda_blackwell",
            "NVDA",
            "NVIDIA beats data-center revenue estimates on Blackwell AI GPU ramp",
            "NVIDIA reported strong quarterly data-center growth driven by hyperscaler demand "
            "for Blackwell GPUs and CUDA software ecosystem adoption. Gross margin remained above 73%.",
            recent,
        ),
        (
            "news_aapl_services",
            "AAPL",
            "Apple services segment hits record revenue while China iPhone shipments stabilize",
            "Apple posted double-digit expansion in App Store and iCloud services recurring revenue, "
            "offsetting softer hardware upgrades in Greater China.",
            recent,
        ),
        (
            "news_msft_azure",
            "MSFT",
            "Microsoft Azure cloud growth accelerates on enterprise Copilot and AI inference workloads",
            "Azure revenue grew 33% year-over-year with AI services contributing 12 percentage points "
            "of growth alongside higher capital expenditure on GPU clusters.",
            mid,
        ),
        (
            "news_btc_etf",
            "BTC-USD",
            "Bitcoin rallies past key resistance on record spot ETF institutional inflows",
            "Spot Bitcoin ETFs logged five consecutive days of net institutional inflows as macro "
            "liquidity expectations improved following dovish central bank commentary.",
            recent,
        ),
        (
            "news_eth_staking",
            "ETH-USD",
            "Ethereum Layer-2 activity hits all-time high as blob fees remain low",
            "Rollup transaction throughput on Arbitrum and Base surged after Dencun blob fee reductions, "
            "while ETH staking participation climbed above 28% of circulating supply.",
            mid,
        ),
        (
            "news_azn_oncology",
            "AZN.L",
            "AstraZeneca raises full-year guidance after Phase 3 oncology trial success",
            "UK pharmaceutical giant AstraZeneca upgraded revenue outlook following strong clinical "
            "efficacy data for its lung cancer antibody-drug conjugate portfolio.",
            recent,
        ),
        (
            "news_bp_buyback",
            "BP.L",
            "BP maintains quarterly share buyback despite lower refining margins",
            "London-listed energy major BP reported softer refining spreads but reaffirmed its "
            "quarterly dividend and $1.75B share repurchase commitment.",
            mid,
        ),
        (
            "news_hsba_asia",
            "HSBA.L",
            "HSBC wealth management inflows surge in Hong Kong and Singapore",
            "HSBC Holdings announced stronger fee income from Asian wealth management and private "
            "banking, helping cushion net interest margin normalization.",
            mid,
        ),
        (
            "news_tsla_robotaxi",
            "TSLA",
            "Tesla energy storage deployments hit quarterly record as EV margins narrow",
            "Tesla Megapack utility storage deployments doubled year-over-year while automotive "
            "gross margins faced competitive pricing pressure in Europe and China.",
            recent,
        ),
        (
            "news_nvda_old",
            "NVDA",
            "Historical archive: NVIDIA gaming GPU inventory normalization in 2023",
            "Older archive report discussing channel inventory adjustments in consumer gaming graphics cards.",
            old,
        ),
    ]
    return [
        SourceDocument(
            doc_id=doc_id,
            ticker=ticker,
            title=title,
            content=content,
            source="eval_news",
            url=f"https://example.local/news/{doc_id}",
            published_at=pub,
        )
        for doc_id, ticker, title, content, pub in items
    ]


EVAL_QUERIES: list[dict[str, Any]] = [
    {"q": "VUAG 的年化费率 TER 是多少？", "expected_tickers": ["VUAG"]},
    {"q": "哪只追踪 S&P 500 的 ETF 基金规模最大？", "expected_tickers": ["CSP1"]},
    {"q": "ISIN IE00BFMXXD54 对应哪只 ETF？", "expected_tickers": ["VUAG"]},
    {"q": "IE00B5BMR087 是哪家发行的标普500基金？", "expected_tickers": ["CSP1"]},
    {"q": "SWDA 追踪什么指数，覆盖多少个发达国家？", "expected_tickers": ["SWDA"]},
    {"q": "HMWS 相比 SWDA 在费率上有什么优势？", "expected_tickers": ["HMWS"]},
    {"q": "哪只全球全市场 ETF 是累积型且包含新兴市场？", "expected_tickers": ["VWRP"]},
    {"q": "VWRP 和 VWRL 哪个是分红派息型 Distributing？", "expected_tickers": ["VWRL"]},
    {"q": "EQQQ 追踪的指数和费率是多少？", "expected_tickers": ["EQQQ"]},
    {"q": "哪只纳斯达克 100 科技 ETF 在清单里？", "expected_tickers": ["EQQQ"]},
    {"q": "IUSA 是分红型还是累积型标普 500 ETF？", "expected_tickers": ["IUSA"]},
    {"q": "哪只 ETF 采用合成复制 Synthetic Swap 且有对手方风险？", "expected_tickers": ["XDWD"]},
    {"q": "Xtrackers MSCI World Swap 的 counterparty risk 说明", "expected_tickers": ["XDWD"]},
    {"q": "IEEM 是否包含新兴市场小盘股 small-caps？", "expected_tickers": ["IEEM"]},
    {"q": "MSCI Emerging Markets IMI 卫星配置 ETF 是哪只？", "expected_tickers": ["IEEM"]},
    {"q": "What is the TER of Vanguard FTSE All-World Accumulating VWRP?", "expected_tickers": ["VWRP"]},
    {"q": "Which ETF tracks NASDAQ-100 non-financial companies?", "expected_tickers": ["EQQQ"]},
    {"q": "iShares Core MSCI World UCITS ETF fund size and replication", "expected_tickers": ["SWDA"]},
    {"q": "HSBC MSCI World UCITS ETF lower cost option", "expected_tickers": ["HMWS"]},
    {"q": "Vanguard FTSE All-World Distributing share class", "expected_tickers": ["VWRL"]},
    {"q": "older distributing share class of iShares S&P 500", "expected_tickers": ["IUSA"]},
    {"q": "synthetic swap replication ETF counterparty risk", "expected_tickers": ["XDWD"]},
    {"q": "emerging markets satellite ETF with IMI small caps", "expected_tickers": ["IEEM"]},
    {"q": "Vanguard S&P 500 UCITS ETF Accumulating Ireland domicile", "expected_tickers": ["VUAG"]},
    {"q": "NVIDIA Blackwell GPU 数据中心营收为什么超预期？", "expected_tickers": ["NVDA"]},
    {"q": "NVDA gross margin and CUDA ecosystem demand", "expected_tickers": ["NVDA"]},
    {"q": "Apple services App Store iCloud record revenue", "expected_tickers": ["AAPL"]},
    {"q": "苹果服务业务和 Greater China iPhone 情况", "expected_tickers": ["AAPL"]},
    {"q": "Microsoft Azure AI inference and Copilot cloud growth", "expected_tickers": ["MSFT"]},
    {"q": "微软 Azure 增速和 GPU 集群资本开支", "expected_tickers": ["MSFT"]},
    {"q": "Bitcoin spot ETF institutional inflows rally", "expected_tickers": ["BTC-USD"]},
    {"q": "比特币现货 ETF 机构资金流入新闻", "expected_tickers": ["BTC-USD"]},
    {"q": "Ethereum Layer-2 Arbitrum Base blob fees staking", "expected_tickers": ["ETH-USD"]},
    {"q": "以太坊 L2 活跃度和质押率变化", "expected_tickers": ["ETH-USD"]},
    {"q": "AstraZeneca Phase 3 oncology trial guidance upgrade", "expected_tickers": ["AZN.L"]},
    {"q": "阿斯利康抗癌药三期临床上调业绩指引", "expected_tickers": ["AZN.L"]},
    {"q": "BP quarterly share buyback and refining margins", "expected_tickers": ["BP.L"]},
    {"q": "HSBC Hong Kong Singapore wealth management inflows", "expected_tickers": ["HSBA.L"]},
    {"q": "Tesla Megapack energy storage record vs EV margins", "expected_tickers": ["TSLA"]},
    {"q": "特斯拉 Megapack 储能业务和电动车毛利率压力", "expected_tickers": ["TSLA"]},
]

# 10 out-of-domain / unanswerable queries to evaluate abstention threshold accuracy
ABSTENTION_QUERIES: list[str] = [
    "贵州茅台 600519 2026年中期分红方案是多少？",
    "日本丰田汽车最新固态电池量产时间表是什么？",
    "How many calories are in a pepperoni pizza?",
    "请推荐一款适合初学者的微单相机镜头",
    "巴西大豆出口关税下个月会调整吗？",
    "What is the weather forecast for Paris tomorrow?",
    "宁德时代匈牙利工厂二期产能规划多少 GWh？",
    "解释量子力学中的薛定谔猫思想实验",
    "Who won the UEFA Champions League final in 1999?",
    "沙特阿美原油每日配额最新决议细节是什么？",
]


def benchmark_vector_stores(n_vectors: int = 10_000, dim: int = 512, n_queries: int = 50) -> dict[str, Any]:
    """Compare FAISS IndexFlatIP vs NumPy BLAS dot-product at 10k-chunk scale."""
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((n_vectors, dim), dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    queries = rng.standard_normal((n_queries, dim), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    results: dict[str, Any] = {"n_vectors": n_vectors, "dim": dim, "n_queries": n_queries}

    np_store = NumpyVectorStore(dim=dim)
    np_store.build(mat)
    np_store.search_top_k(queries[0], 10)  # warmup
    np_times = []
    for q in queries:
        t0 = time.perf_counter()
        np_store.search_top_k(q, 10)
        np_times.append((time.perf_counter() - t0) * 1000.0)
    results["numpy_avg_ms"] = round(sum(np_times) / len(np_times), 3)
    results["numpy_p95_ms"] = round(sorted(np_times)[int(len(np_times) * 0.95)], 3)

    try:
        faiss_store = FaissVectorStore(dim=dim)
        faiss_store.build(mat)
        faiss_store.search_top_k(queries[0], 10)  # warmup
        f_times = []
        for q in queries:
            t0 = time.perf_counter()
            faiss_store.search_top_k(q, 10)
            f_times.append((time.perf_counter() - t0) * 1000.0)
        results["faiss_avg_ms"] = round(sum(f_times) / len(f_times), 3)
        results["faiss_p95_ms"] = round(sorted(f_times)[int(len(f_times) * 0.95)], 3)
        results["faiss_speedup"] = round(results["numpy_avg_ms"] / max(results["faiss_avg_ms"], 1e-6), 2)
    except ImportError:
        results["faiss_avg_ms"] = None

    return results


def _gpu_telemetry() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "cuda_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            }
    except ImportError:
        pass
    return {"cuda_available": False, "gpu_name": None, "peak_vram_mb": 0.0}


def run_rag_ablation(
    backend: str = "light",
    top_k: int = 5,
    warmup_rounds: int = 2,
) -> dict[str, Any]:
    """Execute retrieval ablation, abstention evaluation, and vector store scaling benchmark."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    docs = build_etf_profile_documents() + _build_eval_news_docs()
    embedder = create_embedder(backend)
    reranker = create_reranker(backend)
    retriever = HybridRetriever(embedder=embedder, reranker=reranker)
    chunk_count = retriever.index_documents(docs)

    for _ in range(warmup_rounds):
        retriever.search(EVAL_QUERIES[0]["q"], top_k=top_k, mode="hybrid_rerank")

    summary: dict[str, dict[str, Any]] = {}
    for mode in MODES:
        hit_at_1 = 0
        hit_at_k = 0
        mrr_total = 0.0
        latencies: list[float] = []

        for case in EVAL_QUERIES:
            expected = {t.upper() for t in case["expected_tickers"]}
            res = retriever.search(case["q"], top_k=top_k, mode=mode)
            latencies.append(res.total_ms)

            hit_tickers = [h.chunk.ticker for h in res.hits]
            if hit_tickers and hit_tickers[0] in expected:
                hit_at_1 += 1

            first_rank = None
            for rank, tk in enumerate(hit_tickers, start=1):
                if tk in expected:
                    first_rank = rank
                    break
            if first_rank is not None:
                hit_at_k += 1
                mrr_total += 1.0 / first_rank

        n = len(EVAL_QUERIES)
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, max(0, int(len(sorted_lat) * 0.95)))
        summary[mode] = {
            "precision_at_1": round(hit_at_1 / n, 4),
            "recall_at_5": round(hit_at_k / n, 4),
            "mrr_at_5": round(mrr_total / n, 4),
            "avg_ms": round(sum(latencies) / n, 2),
            "p95_ms": round(sorted_lat[p95_idx], 2),
        }

    # Abstention evaluation on 10 out-of-domain queries
    is_neural = reranker.name != "lexical-overlap-reranker"
    abstain_threshold = 0.25 if is_neural else 0.12
    abstained = 0
    in_domain_passed = 0
    for q in ABSTENTION_QUERIES:
        r = retriever.search(q, top_k=3, mode="hybrid_rerank", abstention_threshold=abstain_threshold)
        if r.low_confidence:
            abstained += 1
    for case in EVAL_QUERIES:
        r = retriever.search(
            case["q"], top_k=3, mode="hybrid_rerank", abstention_threshold=abstain_threshold
        )
        if not r.low_confidence:
            in_domain_passed += 1

    gpu_info = _gpu_telemetry()
    stats = retriever.stats()
    embedder.unload()
    reranker.unload()

    vec_bench = benchmark_vector_stores(n_vectors=10_000, dim=int(stats["embedding_dim"]), n_queries=50)

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "backend": backend,
        "gpu": gpu_info,
        "corpus_docs": len(docs),
        "corpus_chunks": chunk_count,
        "query_count": len(EVAL_QUERIES),
        "abstention": {
            "threshold": abstain_threshold,
            "ood_queries": len(ABSTENTION_QUERIES),
            "ood_abstention_acc": round(abstained / len(ABSTENTION_QUERIES), 4),
            "in_domain_acceptance": round(in_domain_passed / len(EVAL_QUERIES), 4),
        },
        "vector_benchmark": vec_bench,
        "retriever_stats": stats,
        "modes": summary,
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    stats = result["retriever_stats"]
    gpu = result["gpu"]
    abst = result["abstention"]
    vb = result["vector_benchmark"]

    gpu_line = (
        f"`{gpu['gpu_name']}` (Peak VRAM: `{gpu['peak_vram_mb']} MB`)"
        if gpu.get("cuda_available")
        else "CPU-only"
    )
    lines = [
        "# FundPilot Benchmarks & Ablation Reports",
        "",
        "## M2 — Financial Hybrid RAG Retrieval & Abstention Ablation",
        "",
        f"- **Evaluated at (UTC)**: `{result['evaluated_at']}`",
        f"- **Environment**: Python `{result['python']}` on `{result['platform']}`",
        f"- **Accelerator**: {gpu_line}",
        f"- **Vector Store**: `{stats['vector_backend']}` | **Embedder**: `{stats['embedder']}` (`{stats['embedder_device']}`, dim={stats['embedding_dim']})",
        f"- **Reranker**: `{stats['reranker']}` (`{stats['reranker_device']}`)",
        f"- **Corpus**: {result['corpus_docs']} documents → {result['corpus_chunks']} chunks | **In-Domain Queries**: {result['query_count']} | **OOD Abstention Queries**: {abst['ood_queries']}",
        "",
        "### Retrieval Ablation (40 Bilingual Financial Queries)",
        "",
        "| Retrieval Mode | Precision@1 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        m = result["modes"][mode]
        lines.append(
            f"| `{mode}` | {m['precision_at_1']:.1%} | {m['recall_at_5']:.1%} | "
            f"{m['mrr_at_5']:.4f} | {m['avg_ms']:.2f} | {m['p95_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Out-of-Domain Abstention Guardrail",
            "",
            f"- **Calibrated Rerank Threshold**: `{abst['threshold']}`",
            f"- **OOD Abstention Accuracy** (10 unanswerable queries correctly flagged `low_confidence`): **{abst['ood_abstention_acc']:.1%}**",
            f"- **In-Domain Acceptance Rate** (40 answerable queries passing threshold): **{abst['in_domain_acceptance']:.1%}**",
            "",
            f"### Vector Store Scaling Benchmark ({vb['n_vectors']:,} vectors × {vb['dim']}d, {vb['n_queries']} queries)",
            "",
            "| Backend | Avg Top-10 Latency (ms) | P95 Latency (ms) | Speedup vs NumPy |",
            "|---|---:|---:|---:|",
            f"| `NumpyVectorStore` (BLAS) | {vb['numpy_avg_ms']:.3f} | {vb['numpy_p95_ms']:.3f} | 1.00x |",
        ]
    )
    if vb.get("faiss_avg_ms") is not None:
        lines.append(
            f"| `FaissVectorStore` (`IndexFlatIP`) | {vb['faiss_avg_ms']:.3f} | {vb['faiss_p95_ms']:.3f} | **{vb['faiss_speedup']:.2f}x** |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FundPilot Hybrid RAG ablation benchmark.")
    parser.add_argument("--backend", choices=("auto", "light", "neural"), default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--write-report", action="store_true", help="Write docs/BENCHMARKS.md")
    args = parser.parse_args()

    result = run_rag_ablation(backend=args.backend, top_k=args.top_k)
    md = render_markdown_report(result)
    print(md)

    if args.write_report:
        out_path = ROOT_DIR / "docs" / "BENCHMARKS.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
