"""Authoritative Public Benchmarks: BEIR FiQA-2018 (57k docs), Cross-Domain OOD AUROC, & HaluBench Critic.

Zero mocked LLM calls, zero self-authored benchmark questions:
  1. BEIR FiQA-2018 (`BeIR/fiqa` + `BeIR/fiqa-qrels`, NeurIPS 2021):
     - Indexes ALL 57,638 real financial documents into FAISS `IndexFlatIP` + BM25 on RTX 4060 CUDA FP16
     - Evaluates official `test.tsv` (648 queries) across `bm25`, `dense`, `hybrid`, `hybrid_rerank`
     - Reports official `NDCG@10`, `Recall@10`, `MRR@10`, `Precision@1`, and latency
  2. Cross-Domain Public OOD Abstention Benchmark (over the 57,638-doc FiQA financial index):
     - 100 in-domain financial queries (`BeIR/fiqa` test) vs 100 public non-finance OOD queries
       (`PatronusAI/HaluBench` `DROP` & `pubmedQA` splits)
     - Reports threshold-free ROC-AUC (AUROC), OOD abstention rate, and in-domain acceptance rate
  3. PatronusAI HaluBench (`PatronusAI/HaluBench`, FinanceBench split — real LLM hallucination detection):
     - Balanced 100-sample slice (50 grounded `PASS` + 50 hallucinated `FAIL`)
     - Evaluates FundPilot's real `Critic` powered by live local Ollama `qwen2.5:7b` (`temp=0.0`)
     - Reports Accuracy, Hallucination Precision, Hallucination Recall, and Macro/Hallucination F1

Run:
    uv run --with pyarrow python evals/beir_fiqa_and_halubench.py --model qwen2.5:7b --append-report
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fundpilot.agent.critic import Critic
from fundpilot.llm.provider import OpenAICompatibleProvider
from fundpilot.rag.bm25 import BM25Index
from fundpilot.rag.chunker import RagChunk
from fundpilot.rag.embedder import create_embedder
from fundpilot.rag.reranker import create_reranker
from fundpilot.rag.retriever import HybridRetriever, RetrievalMode

CACHE_DIR = ROOT_DIR / ".cache" / "public_benchmarks"

FIQA_CORPUS_URL = (
    "https://huggingface.co/datasets/BeIR/fiqa/resolve/main/corpus/corpus-00000-of-00001.parquet"
)
FIQA_QUERIES_URL = (
    "https://huggingface.co/datasets/BeIR/fiqa/resolve/main/queries/queries-00000-of-00001.parquet"
)
FIQA_QRELS_TEST_URL = "https://huggingface.co/datasets/BeIR/fiqa-qrels/resolve/main/test.tsv"
HALUBENCH_URL = (
    "https://huggingface.co/datasets/PatronusAI/HaluBench/resolve/main/data/test-00000-of-00001.parquet"
)


def _download_cached(url: str, filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / filename
    if not path.exists() or path.stat().st_size == 0:
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def _compute_ndcg_at_k(ranked_doc_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)
    ideal_rels = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1.0) for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / max(idcg, 1e-12)


def _compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Compute exact ROC-AUC via Mann-Whitney U statistic (1 = in-domain, 0 = OOD)."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _build_fiqa_retriever(backend: str = "neural") -> tuple[HybridRetriever, dict[str, str], dict[str, dict[str, int]]]:
    """Load ALL 57,638 BEIR FiQA-2018 documents directly into FundPilot's HybridRetriever."""
    corpus_path = _download_cached(FIQA_CORPUS_URL, "beir_fiqa_corpus.parquet")
    queries_path = _download_cached(FIQA_QUERIES_URL, "beir_fiqa_queries.parquet")
    qrels_path = _download_cached(FIQA_QRELS_TEST_URL, "beir_fiqa_qrels_test.tsv")

    c_tbl = pq.read_table(corpus_path)
    c_ids = c_tbl["_id"].to_pylist()
    c_titles = c_tbl["title"].to_pylist()
    c_texts = c_tbl["text"].to_pylist()

    q_tbl = pq.read_table(queries_path)
    queries = {
        str(qid): str(qtxt)
        for qid, qtxt in zip(q_tbl["_id"].to_pylist(), q_tbl["text"].to_pylist(), strict=True)
    }

    qrels: dict[str, dict[str, int]] = {}
    reader = csv.DictReader(io.StringIO(qrels_path.read_text(encoding="utf-8")), delimiter="\t")
    for row in reader:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = int(float(row["score"]))
        if score > 0:
            qrels.setdefault(qid, {})[cid] = score

    embedder = create_embedder(backend=backend)
    reranker = create_reranker(backend=backend)
    retriever = HybridRetriever(embedder=embedder, reranker=reranker)

    # Build 1 chunk per FiQA document (standard BEIR document-level evaluation)
    chunks: list[RagChunk] = []
    texts_for_index: list[str] = []
    for cid, title, text in zip(c_ids, c_titles, c_texts, strict=True):
        doc_id = str(cid)
        full_text = f"{title} {text}".strip() if title else str(text).strip()
        chunks.append(
            RagChunk(
                chunk_id=f"{doc_id}#0",
                doc_id=doc_id,
                title=str(title or "")[:180],
                text=full_text[:1500],
                ticker=None,
                source="BEIR-FiQA-2018",
                url="",
                published_at=None,
                chunk_index=0,
            )
        )
        texts_for_index.append(full_text[:1500])

    print(f"[BEIR FiQA-2018] Fitting BM25 & encoding {len(chunks):,} documents on {embedder.device}...", flush=True)
    t0 = time.perf_counter()
    bm25 = BM25Index()
    bm25.fit(texts_for_index)

    # Cache FiQA embeddings on disk so re-runs are instant
    emb_cache = CACHE_DIR / f"fiqa_emb_{embedder.name.replace('/', '_')}.npy"
    if emb_cache.exists():
        embeddings = np.load(emb_cache)
    else:
        batch_vecs: list[np.ndarray] = []
        bs = 256
        for start in range(0, len(texts_for_index), bs):
            batch_vecs.append(embedder.encode(texts_for_index[start : start + bs]))
            if (start // bs) % 40 == 0:
                print(f"  encoded {min(start + bs, len(texts_for_index)):,}/{len(texts_for_index):,}", flush=True)
        embeddings = np.vstack(batch_vecs).astype(np.float32)
        np.save(emb_cache, embeddings)

    retriever._chunks = chunks
    retriever._bm25 = bm25
    retriever.vector_store.build(embeddings)
    print(f"[BEIR FiQA-2018] Index ready in {time.perf_counter() - t0:.1f}s (FAISS={retriever.vector_store.backend_name})", flush=True)
    return retriever, queries, qrels


def run_beir_fiqa_eval(
    retriever: HybridRetriever,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    *,
    rerank_query_limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate official BEIR FiQA-2018 test queries across BM25 / Dense / Hybrid / Hybrid+Rerank."""
    eval_qids = [qid for qid in qrels if qid in queries]
    if rerank_query_limit is not None:
        eval_qids = eval_qids[:rerank_query_limit]

    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    mode_metrics: dict[str, Any] = {}

    for mode in modes:
        ndcg10_sum = 0.0
        recall10_sum = 0.0
        mrr10_sum = 0.0
        p1_sum = 0.0
        latencies: list[float] = []

        for qid in eval_qids:
            rel_map = qrels[qid]
            t0 = time.perf_counter()
            res = retriever.search(
                queries[qid],
                top_k=10,
                candidate_k=25,
                mode=mode,
                recency_half_life_days=0.0,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            ranked_ids = [h.chunk.doc_id for h in res.hits]
            ndcg10_sum += _compute_ndcg_at_k(ranked_ids, rel_map, k=10)
            hits_found = sum(1 for did in ranked_ids[:10] if rel_map.get(did, 0) > 0)
            recall10_sum += hits_found / max(len(rel_map), 1)
            if ranked_ids and rel_map.get(ranked_ids[0], 0) > 0:
                p1_sum += 1.0
            first_rank = next((i + 1 for i, did in enumerate(ranked_ids[:10]) if rel_map.get(did, 0) > 0), None)
            if first_rank is not None:
                mrr10_sum += 1.0 / first_rank

        n = len(eval_qids)
        latencies.sort()
        mode_metrics[mode] = {
            "ndcg_at_10": round(ndcg10_sum / n, 4),
            "recall_at_10": round(recall10_sum / n, 4),
            "mrr_at_10": round(mrr10_sum / n, 4),
            "precision_at_1": round(p1_sum / n, 4),
            "avg_latency_ms": round(sum(latencies) / n, 2),
            "p95_latency_ms": round(latencies[min(n - 1, math.ceil(n * 0.95) - 1)], 2),
        }
        print(
            f"[BEIR FiQA-2018 {mode:13s}] NDCG@10={mode_metrics[mode]['ndcg_at_10']:.4f} | "
            f"Recall@10={mode_metrics[mode]['recall_at_10']:.1%} | MRR@10={mode_metrics[mode]['mrr_at_10']:.4f} | "
            f"avg={mode_metrics[mode]['avg_latency_ms']:.1f}ms",
            flush=True,
        )

    return {
        "dataset": "BeIR/fiqa (FiQA-2018 official test split)",
        "corpus_docs": retriever.chunk_count,
        "num_queries": len(eval_qids),
        "embedder": retriever.embedder.name,
        "reranker": retriever.reranker.name,
        "vector_backend": retriever.vector_store.backend_name,
        "modes": mode_metrics,
    }


def run_cross_domain_ood_eval(
    retriever: HybridRetriever,
    fiqa_queries: dict[str, str],
    fiqa_qrels: dict[str, dict[str, int]],
    halu_rows: list[dict[str, Any]],
    *,
    per_class: int = 100,
    threshold: float = 0.25,
) -> dict[str, Any]:
    """Evaluate Cross-Domain OOD Abstention: 100 FiQA financial queries vs 100 DROP/PubMedQA OOD queries."""
    in_domain_qs = [fiqa_queries[qid] for qid in list(fiqa_qrels.keys())[:per_class] if qid in fiqa_queries]
    ood_qs: list[str] = []
    seen_ood: set[str] = set()
    for row in halu_rows:
        if row["source_ds"] in {"DROP", "pubmedQA"}:
            q = str(row["question"]).strip()
            if q and q not in seen_ood:
                seen_ood.add(q)
                ood_qs.append(q)
            if len(ood_qs) >= per_class:
                break

    scores: list[float] = []
    labels: list[int] = []  # 1 = in-domain, 0 = OOD
    id_accept = 0
    ood_abstain = 0

    for q in in_domain_qs:
        res = retriever.search(q, top_k=5, candidate_k=20, mode="hybrid_rerank", recency_half_life_days=0.0, abstention_threshold=threshold)
        top_score = float(res.hits[0].rerank_score or 0.0) if res.hits else 0.0
        scores.append(top_score)
        labels.append(1)
        if not res.low_confidence:
            id_accept += 1

    for q in ood_qs:
        res = retriever.search(q, top_k=5, candidate_k=20, mode="hybrid_rerank", recency_half_life_days=0.0, abstention_threshold=threshold)
        top_score = float(res.hits[0].rerank_score or 0.0) if res.hits else 0.0
        scores.append(top_score)
        labels.append(0)
        if res.low_confidence:
            ood_abstain += 1

    auroc = _compute_auroc(scores, labels)
    # OOD detection F1 (positive class = OOD detected)
    tp = ood_abstain
    fp = len(in_domain_qs) - id_accept
    fn = len(ood_qs) - ood_abstain
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    print(
        f"[Cross-Domain OOD] AUROC={auroc:.4f} | OOD Abstain={ood_abstain}/{len(ood_qs)} ({rec:.1%}) | "
        f"In-Domain Accept={id_accept}/{len(in_domain_qs)} ({id_accept/len(in_domain_qs):.1%}) | F1={f1:.4f}",
        flush=True,
    )
    return {
        "in_domain_source": f"BeIR/fiqa ({len(in_domain_qs)} queries)",
        "ood_source": f"DROP + PubMedQA ({len(ood_qs)} queries)",
        "threshold": threshold,
        "auroc": round(auroc, 4),
        "ood_abstention_rate": round(rec, 4),
        "in_domain_acceptance_rate": round(id_accept / max(len(in_domain_qs), 1), 4),
        "ood_precision": round(prec, 4),
        "ood_f1": round(f1, 4),
    }


def run_halubench_critic_eval(
    halu_rows: list[dict[str, Any]],
    provider: OpenAICompatibleProvider,
    *,
    per_label: int = 40,
) -> dict[str, Any]:
    """Evaluate FundPilot's live LLM Critic on PatronusAI/HaluBench FinanceBench split (balanced PASS/FAIL)."""
    fb_pass = [r for r in halu_rows if r["source_ds"] == "FinanceBench" and r["label"] == "PASS"][:per_label]
    fb_fail = [r for r in halu_rows if r["source_ds"] == "FinanceBench" and r["label"] == "FAIL"][:per_label]
    samples = fb_pass + fb_fail

    critic = Critic(llm_fn=lambda sys_p, usr_p: provider.ask(sys_p, usr_p, temperature=0.0))

    tp = fp = tn = fn = 0  # Positive class = FAIL (hallucination detected!)
    latencies: list[int] = []

    for idx, row in enumerate(samples, start=1):
        is_hallucination = row["label"] == "FAIL"
        raw_data = {
            "task_0_news_rag": {
                "hits": [
                    {
                        "citation": "[1]",
                        "title": "SEC Filing Evidence",
                        "text": str(row["passage"])[:2500],
                    }
                ]
            }
        }
        t0 = time.perf_counter()
        verdict = critic.verify(
            question=str(row["question"]),
            answer=str(row["answer"]),
            raw_data=raw_data,
            lang="en",
        )
        latencies.append(int((time.perf_counter() - t0) * 1000))
        pred_hallucination = not verdict.valid

        if is_hallucination and pred_hallucination:
            tp += 1
        elif (not is_hallucination) and pred_hallucination:
            fp += 1
        elif (not is_hallucination) and (not pred_hallucination):
            tn += 1
        else:
            fn += 1

        if idx % 20 == 0 or idx == len(samples):
            print(f"[HaluBench Critic {idx:02d}/{len(samples)}] TP={tp} FP={fp} TN={tn} FN={fn}", flush=True)

    n = len(samples)
    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "dataset": f"PatronusAI/HaluBench (FinanceBench split, {len(fb_pass)} PASS + {len(fb_fail)} FAIL)",
        "model": provider.model,
        "total_cases": n,
        "accuracy": round(acc, 4),
        "hallucination_precision": round(prec, 4),
        "hallucination_recall": round(rec, 4),
        "hallucination_f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "avg_latency_ms": round(sum(latencies) / max(n, 1), 1),
    }


def render_markdown_section(
    fiqa: dict[str, Any],
    ood: dict[str, Any],
    halu: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "## Public Benchmarks II — BEIR FiQA-2018, Cross-Domain OOD AUROC & HaluBench Critic",
        "",
        f"- **Evaluated at (UTC)**: `{now}`",
        "",
        f"### 1. BEIR FiQA-2018 Financial Information Retrieval ({fiqa['corpus_docs']:,} Docs, {fiqa['num_queries']} Official Test Queries)",
        "",
        f"- **Stack**: `{fiqa['embedder']}` (CUDA FP16) + `{fiqa['reranker']}` + `{fiqa['vector_backend']}` (unmodified `BeIR/fiqa` + `BeIR/fiqa-qrels/test.tsv`)",
        "",
        "| Retrieval Mode | NDCG@10 | Recall@10 | MRR@10 | Precision@1 | Avg Latency (ms) | P95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in fiqa["modes"].items():
        lines.append(
            f"| `{mode}` | **{m['ndcg_at_10']:.4f}** | {m['recall_at_10']:.1%} | {m['mrr_at_10']:.4f} | "
            f"{m['precision_at_1']:.1%} | {m['avg_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### 2. Cross-Domain Public OOD Retrieval Abstention (over 57,638 FiQA Financial Docs)",
            "",
            f"- **In-Domain**: {ood['in_domain_source']} · **Out-of-Domain**: {ood['ood_source']} · **Threshold**: `{ood['threshold']}`",
            "",
            "| ROC-AUC (AUROC) | OOD Abstention Rate | In-Domain Acceptance | OOD Precision | OOD F1 |",
            "|---:|---:|---:|---:|---:|",
            f"| **{ood['auroc']:.4f}** | **{ood['ood_abstention_rate']:.1%}** | {ood['in_domain_acceptance_rate']:.1%} | {ood['ood_precision']:.1%} | **{ood['ood_f1']:.4f}** |",
            "",
            f"### 3. PatronusAI HaluBench (FinanceBench Split) — Live `{halu['model']}` Critic Hallucination Detection",
            "",
            f"- **Dataset**: {halu['dataset']} (`temperature=0.0`, real FundPilot `Critic`)",
            "",
            "| Accuracy | Hallucination Precision | Hallucination Recall | Hallucination F1 | Confusion (TP/FP/TN/FN) | Avg Latency (ms) |",
            "|---:|---:|---:|---:|---|---:|",
            f"| **{halu['accuracy']:.1%}** | {halu['hallucination_precision']:.1%} | {halu['hallucination_recall']:.1%} | **{halu['hallucination_f1']:.4f}** | `{halu['tp']}/{halu['fp']}/{halu['tn']}/{halu['fn']}` | {halu['avg_latency_ms']:.0f} |",
            "",
        ]
    )
    return "\n".join(lines)


def _upsert_benchmark_section(report_path: Path, marker: str, section_md: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else "# FundPilot Benchmarks & Ablation Reports\n\n"
    )
    if marker in existing:
        head, tail = existing.split(marker, 1)
        next_h2 = tail.find("\n## ")
        remainder = tail[next_h2 + 1 :] if next_h2 != -1 else ""
        updated = head.rstrip() + "\n\n" + section_md.strip() + ("\n\n" + remainder.lstrip() if remainder else "\n")
    else:
        updated = existing.rstrip() + "\n\n" + section_md.strip() + "\n"
    report_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEIR FiQA-2018, Cross-Domain OOD, and HaluBench Critic evals.")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--rag-backend", default="neural")
    parser.add_argument("--fiqa-queries", type=int, default=648)
    parser.add_argument("--ood-per-class", type=int, default=100)
    parser.add_argument("--halu-per-label", type=int, default=40)
    parser.add_argument("--append-report", action="store_true")
    args = parser.parse_args()

    retriever, fiqa_queries, fiqa_qrels = _build_fiqa_retriever(backend=args.rag_backend)
    fiqa_res = run_beir_fiqa_eval(retriever, fiqa_queries, fiqa_qrels, rerank_query_limit=args.fiqa_queries)

    halu_path = _download_cached(HALUBENCH_URL, "halubench_test.parquet")
    h_tbl = pq.read_table(halu_path)
    halu_rows = h_tbl.to_pylist()

    ood_res = run_cross_domain_ood_eval(
        retriever, fiqa_queries, fiqa_qrels, halu_rows, per_class=args.ood_per_class
    )

    # Free GPU RAG models before running Ollama Critic to preserve 8 GB VRAM headroom
    retriever.embedder.unload()
    retriever.reranker.unload()

    provider = OpenAICompatibleProvider(
        provider_name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model=args.model,
        api_key="",
        timeout=120.0,
    )
    halu_res = run_halubench_critic_eval(halu_rows, provider, per_label=args.halu_per_label)

    md = render_markdown_section(fiqa_res, ood_res, halu_res)
    print("\n" + md)
    if args.append_report:
        out = ROOT_DIR / "docs" / "BENCHMARKS.md"
        _upsert_benchmark_section(out, "## Public Benchmarks II — BEIR FiQA-2018", md)
        print(f"Updated report -> {out}")


if __name__ == "__main__":
    main()
