"""Two-stage Hybrid RAG retriever backed by BM25 + FAISS/NumPy Dense + RRF + Reranker."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fundpilot.config import RAG_INDEX_DIR, parse_iso_utc, utc_now
from fundpilot.rag.bm25 import BM25Index
from fundpilot.rag.chunker import RagChunk, SourceDocument, chunk_document
from fundpilot.rag.embedder import BaseEmbedder, create_embedder
from fundpilot.rag.ingest import build_etf_profile_documents, load_local_markdown_documents
from fundpilot.rag.reranker import BaseReranker, create_reranker
from fundpilot.rag.vector_store import BaseVectorStore, create_vector_store

logger = logging.getLogger(__name__)

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


@dataclass
class SearchHit:
    rank: int
    chunk: RagChunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation": f"[{self.rank}]",
            "rank": self.rank,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "ticker": self.chunk.ticker,
            "title": self.chunk.title,
            "source": self.chunk.source,
            "url": self.chunk.url,
            "published_at": self.chunk.published_at,
            "text": self.chunk.text,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 4),
            "dense_score": round(self.dense_score, 4),
            "rrf_score": round(self.rrf_score, 6),
            "rerank_score": round(self.rerank_score, 6) if self.rerank_score is not None else None,
        }


@dataclass
class RetrievalResult:
    query: str
    mode: RetrievalMode
    hits: list[SearchHit]
    bm25_ms: float
    dense_ms: float
    rerank_ms: float
    total_ms: float
    low_confidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "low_confidence": self.low_confidence,
            "hits": [h.to_dict() for h in self.hits],
            "timings_ms": {
                "bm25": round(self.bm25_ms, 2),
                "dense": round(self.dense_ms, 2),
                "rerank": round(self.rerank_ms, 2),
                "total": round(self.total_ms, 2),
            },
        }


def _recency_multiplier(published_at: str | None, half_life_days: float) -> float:
    """Apply gentle exponential recency decay for news while leaving timeless profiles at 1.0."""
    if not published_at or half_life_days <= 0:
        return 1.0
    dt = parse_iso_utc(published_at)
    if dt is None:
        return 1.0
    age_days = max(0.0, (utc_now() - dt).total_seconds() / 86400.0)
    decay = math.exp(-math.log(2.0) * age_days / half_life_days)
    return 0.70 + 0.30 * decay


class HybridRetriever:
    """Thread-safe two-stage hybrid retrieval engine backed by BM25 + FAISS/NumPy + Reranker."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        vector_store: BaseVectorStore | None = None,
        *,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder or create_embedder()
        self.reranker = reranker or create_reranker()
        self.vector_store = vector_store or create_vector_store(dim=self.embedder.dim)
        self.rrf_k = rrf_k
        self._lock = threading.RLock()
        self._chunks: list[RagChunk] = []
        self._bm25 = BM25Index()

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    @property
    def doc_count(self) -> int:
        with self._lock:
            return len({c.doc_id for c in self._chunks})

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "doc_count": len({c.doc_id for c in self._chunks}),
                "chunk_count": len(self._chunks),
                "vector_backend": self.vector_store.backend_name,
                "embedder": self.embedder.name,
                "embedder_device": self.embedder.device,
                "embedding_dim": self.vector_store.dim,
                "reranker": self.reranker.name,
                "reranker_device": self.reranker.device,
            }

    def index_documents(
        self,
        documents: list[SourceDocument],
        *,
        max_chars: int = 450,
        overlap: int = 60,
    ) -> int:
        """Chunk documents and rebuild both BM25 and FAISS/NumPy dense vector indices."""
        chunks: list[RagChunk] = []
        seen_chunk_ids: set[str] = set()
        for doc in documents:
            for chunk in chunk_document(doc, max_chars=max_chars, overlap=overlap):
                if chunk.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(chunk.chunk_id)
                    chunks.append(chunk)

        texts = [c.text for c in chunks]
        bm25 = BM25Index()
        bm25.fit(texts)
        embeddings = (
            self.embedder.encode(texts)
            if texts
            else np.zeros((0, self.embedder.dim), dtype=np.float32)
        )

        with self._lock:
            self._chunks = chunks
            self._bm25 = bm25
            self.vector_store.build(embeddings)

        logger.info(
            "Indexed %d documents -> %d chunks (vector=%s, embedder=%s on %s)",
            len(documents),
            len(chunks),
            self.vector_store.backend_name,
            self.embedder.name,
            self.embedder.device,
        )
        return len(chunks)

    def save(self, index_dir: Path = RAG_INDEX_DIR) -> None:
        with self._lock:
            index_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                "embedder": self.embedder.name,
                "vector_backend": self.vector_store.backend_name,
                "chunks": [c.to_dict() for c in self._chunks],
            }
            (index_dir / "chunks.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.vector_store.save(index_dir)

    def load(self, index_dir: Path = RAG_INDEX_DIR) -> bool:
        chunks_file = index_dir / "chunks.json"
        if not chunks_file.exists():
            return False
        try:
            meta = json.loads(chunks_file.read_text(encoding="utf-8"))
            if meta.get("embedder") != self.embedder.name:
                logger.info(
                    "Stored RAG index embedder %s != current %s; rebuild required",
                    meta.get("embedder"),
                    self.embedder.name,
                )
                return False
            if not self.vector_store.load(index_dir):
                return False
            chunks = [RagChunk.from_dict(c) for c in meta.get("chunks", [])]
            if len(chunks) != self.vector_store.size:
                return False
            bm25 = BM25Index()
            bm25.fit([c.text for c in chunks])
            with self._lock:
                self._chunks = chunks
                self._bm25 = bm25
            return True
        except Exception as exc:
            logger.warning("Failed to load RAG index from %s: %s", index_dir, exc)
            return False

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        ticker: str | None = None,
        candidate_k: int = 20,
        recency_half_life_days: float = 30.0,
        min_score: float = 0.0,
        abstention_threshold: float | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked chunks with optional metadata filtering, RRF, reranking, and abstention check."""
        t_start = time.perf_counter()
        bm25_ms = dense_ms = rerank_ms = 0.0

        with self._lock:
            chunks = list(self._chunks)
            bm25 = self._bm25
            vs_size = self.vector_store.size

        if not chunks or not query.strip():
            return RetrievalResult(query, mode, [], 0.0, 0.0, 0.0, 0.0, low_confidence=True)

        norm_ticker = ticker.upper().strip() if ticker else None
        eligible = [
            i for i, c in enumerate(chunks) if norm_ticker is None or c.ticker == norm_ticker
        ]
        if not eligible:
            return RetrievalResult(
                query,
                mode,
                [],
                0.0,
                0.0,
                0.0,
                (time.perf_counter() - t_start) * 1000.0,
                low_confidence=True,
            )

        # ── Stage 1a: BM25 sparse scoring ─────────────────────────────────────
        bm25_scores: list[float] = [0.0] * len(chunks)
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            bm25_scores = bm25.score_all(query)
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        # ── Stage 1b: Dense vector retrieval via FAISS / NumPy ────────────────
        dense_scores: list[float] = [0.0] * len(chunks)
        if mode in ("dense", "hybrid", "hybrid_rerank") and vs_size == len(chunks):
            t0 = time.perf_counter()
            q_vec = self.embedder.encode([query])[0]
            dense_scores = self.vector_store.score_all(q_vec)
            dense_ms = (time.perf_counter() - t0) * 1000.0

        # ── Stage 1c: Mode ranking / Reciprocal Rank Fusion ───────────────────
        bm25_ranked = sorted(eligible, key=lambda i: bm25_scores[i], reverse=True)
        dense_ranked = sorted(eligible, key=lambda i: dense_scores[i], reverse=True)
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}
        dense_rank_map = {idx: rank for rank, idx in enumerate(dense_ranked, start=1)}

        rrf_scores: dict[int, float] = {}
        stage1_scores: dict[int, float] = {}

        for idx in eligible:
            mult = _recency_multiplier(chunks[idx].published_at, recency_half_life_days)
            if mode == "bm25":
                stage1_scores[idx] = bm25_scores[idx] * mult
                rrf_scores[idx] = 0.0
            elif mode == "dense":
                stage1_scores[idx] = dense_scores[idx] * mult
                rrf_scores[idx] = 0.0
            else:
                rrf = (
                    (1.0 / (self.rrf_k + bm25_rank_map[idx]))
                    + (1.0 / (self.rrf_k + dense_rank_map[idx]))
                ) * mult
                rrf_scores[idx] = rrf
                stage1_scores[idx] = rrf

        cand_limit = max(top_k, candidate_k)
        candidates = sorted(eligible, key=lambda i: stage1_scores[i], reverse=True)[:cand_limit]

        # ── Stage 2: Cross-Encoder / Lexical Reranking ────────────────────────
        rerank_map: dict[int, float] = {}
        final_scores: dict[int, float] = dict(stage1_scores)
        is_neural_reranker = self.reranker.name != "lexical-overlap-reranker"

        if mode == "hybrid_rerank" and candidates:
            t0 = time.perf_counter()
            cand_chunks = [chunks[i] for i in candidates]
            r_scores = self.reranker.score(query, cand_chunks)
            rerank_ms = (time.perf_counter() - t0) * 1000.0

            max_rrf = max((rrf_scores[i] for i in candidates), default=1.0) or 1.0
            for idx, raw_r in zip(candidates, r_scores, strict=True):
                # CrossEncoderReranker already emits sigmoid-calibrated probabilities in [0, 1]
                calibrated = float(raw_r)
                rerank_map[idx] = calibrated
                mult = _recency_multiplier(chunks[idx].published_at, recency_half_life_days)
                if is_neural_reranker:
                    final_scores[idx] = (0.90 * calibrated + 0.10 * (rrf_scores[idx] / max_rrf)) * mult
                else:
                    evidence_strength = min(1.0, max(bm25_scores[idx] / 6.0, max(0.0, dense_scores[idx])))
                    final_scores[idx] = (0.75 * calibrated + 0.25 * evidence_strength) * mult

        ranked_final = sorted(candidates, key=lambda i: final_scores[i], reverse=True)
        hits: list[SearchHit] = []
        for idx in ranked_final:
            if final_scores[idx] < min_score:
                continue
            hits.append(
                SearchHit(
                    rank=len(hits) + 1,
                    chunk=chunks[idx],
                    score=final_scores[idx],
                    bm25_score=bm25_scores[idx],
                    dense_score=dense_scores[idx],
                    rrf_score=rrf_scores.get(idx, 0.0),
                    rerank_score=rerank_map.get(idx),
                )
            )
            if len(hits) >= top_k:
                break

        # Evaluate abstention threshold on the top hit's calibrated relevance
        if abstention_threshold is not None:
            if not hits:
                low_conf = True
            else:
                top_signal = hits[0].rerank_score if hits[0].rerank_score is not None else hits[0].score
                low_conf = top_signal < abstention_threshold
        else:
            low_conf = len(hits) == 0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return RetrievalResult(
            query=query,
            mode=mode,
            hits=hits,
            bm25_ms=bm25_ms,
            dense_ms=dense_ms,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
            low_confidence=low_conf,
        )


_GLOBAL_RETRIEVER: HybridRetriever | None = None
_RETRIEVER_LOCK = threading.Lock()


def get_retriever(*, auto_bootstrap: bool = True) -> HybridRetriever:
    """Return process-wide HybridRetriever, bootstrapping from static profiles & local docs."""
    global _GLOBAL_RETRIEVER
    with _RETRIEVER_LOCK:
        if _GLOBAL_RETRIEVER is None:
            retriever = HybridRetriever()
            if not retriever.load(RAG_INDEX_DIR) and auto_bootstrap:
                docs = build_etf_profile_documents() + load_local_markdown_documents()
                if docs:
                    retriever.index_documents(docs)
            _GLOBAL_RETRIEVER = retriever
        return _GLOBAL_RETRIEVER


def reset_retriever() -> None:
    global _GLOBAL_RETRIEVER
    with _RETRIEVER_LOCK:
        if _GLOBAL_RETRIEVER is not None:
            _GLOBAL_RETRIEVER.embedder.unload()
            _GLOBAL_RETRIEVER.reranker.unload()
        _GLOBAL_RETRIEVER = None
