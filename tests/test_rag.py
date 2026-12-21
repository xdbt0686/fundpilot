"""Tests for M2 Hybrid RAG: chunker, BM25, RRF, recency, SemanticCache, Critic citations, API, & eval."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from fundpilot.agent.critic import check_citations
from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager
from fundpilot.rag.bm25 import BM25Index, tokenize_financial
from fundpilot.rag.chunker import SourceDocument, chunk_document
from fundpilot.rag.embedder import HashingDenseEmbedder
from fundpilot.rag.ingest import build_etf_profile_documents
from fundpilot.rag.reranker import LexicalOverlapReranker
from fundpilot.rag.retriever import HybridRetriever
from fundpilot.rag.semantic_cache import SemanticCache


def _make_light_retriever(docs: list[SourceDocument] | None = None) -> HybridRetriever:
    retriever = HybridRetriever(
        embedder=HashingDenseEmbedder(dim=256),
        reranker=LexicalOverlapReranker(),
    )
    retriever.index_documents(docs if docs is not None else build_etf_profile_documents())
    return retriever


def test_financial_tokenizer_preserves_tickers_and_cjk_bigrams():
    toks = tokenize_financial("BP.L 与 BTC-USD 费率 0.07% 持仓重叠")
    assert "bp.l" in toks
    assert "bp" in toks
    assert "btc-usd" in toks
    assert "0.07%" in toks
    assert "持仓" in toks
    assert "重叠" in toks


def test_structure_aware_chunker_respects_paragraphs_and_metadata():
    doc = SourceDocument(
        doc_id="doc1",
        ticker="VUAG",
        title="VUAG Factsheet",
        source="etf_profile",
        content="# Overview\n" + ("A" * 200) + "\n\n# Fees\n" + ("B" * 200) + "\n\n# Risks\n" + ("C" * 200),
    )
    chunks = chunk_document(doc, max_chars=260, overlap=40)
    assert len(chunks) >= 3
    assert all(c.ticker == "VUAG" for c in chunks)
    assert all(c.doc_id == "doc1" for c in chunks)
    assert chunks[0].chunk_id == "doc1:0"


def test_bm25_ranks_exact_ticker_document_first():
    idx = BM25Index()
    idx.fit(
        [
            "VUAG tracks S&P 500 with TER 0.07% accumulating.",
            "XDWD tracks MSCI World via synthetic swap replication.",
            "IEEM tracks MSCI Emerging Markets IMI including small caps.",
        ]
    )
    scores = idx.score_all("XDWD synthetic swap")
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_hybrid_retriever_search_save_and_load(tmp_path: Path):
    retriever = _make_light_retriever()
    res = retriever.search("哪只 ETF 采用合成复制 Synthetic Swap 且有对手方风险？", top_k=3, mode="hybrid_rerank")
    assert res.hits
    assert res.hits[0].chunk.ticker == "XDWD"
    assert res.hits[0].rerank_score is not None

    # Persist and reload from disk
    retriever.save(tmp_path)
    reloaded = HybridRetriever(
        embedder=HashingDenseEmbedder(dim=256),
        reranker=LexicalOverlapReranker(),
    )
    assert reloaded.load(tmp_path) is True
    assert reloaded.chunk_count == retriever.chunk_count
    res2 = reloaded.search("ISIN IE00BFMXXD54", top_k=3, mode="hybrid_rerank")
    assert res2.hits[0].chunk.ticker == "VUAG"


def test_recency_decay_prefers_newer_news_on_tie():
    now = datetime.now(timezone.utc)
    docs = [
        SourceDocument(
            doc_id="old_nvda",
            ticker="NVDA",
            title="NVDA GPU update",
            content="NVIDIA GPU demand update for data center workloads.",
            source="news",
            published_at=(now - timedelta(days=180)).isoformat(timespec="seconds"),
        ),
        SourceDocument(
            doc_id="new_nvda",
            ticker="NVDA",
            title="NVDA GPU update",
            content="NVIDIA GPU demand update for data center workloads.",
            source="news",
            published_at=(now - timedelta(hours=6)).isoformat(timespec="seconds"),
        ),
    ]
    retriever = _make_light_retriever(docs)
    res = retriever.search("NVDA GPU data center", top_k=2, mode="hybrid_rerank")
    assert res.hits[0].chunk.doc_id == "new_nvda"


def test_semantic_cache_hit_scope_isolation_and_stats():
    cache = SemanticCache(embedder=HashingDenseEmbedder(dim=256), similarity_threshold=0.90, ttl_seconds=60)
    cache.put("VUAG 的费率是多少？", {"ai_text": "0.07%", "mode": "fast"}, mode="fast", lang="zh")

    hit, sim = cache.get("VUAG 的费率是多少？", mode="fast", lang="zh")
    assert hit is not None
    assert hit["ai_text"] == "0.07%"
    assert sim >= 0.99

    # Different scope (lang='en') must not collide
    miss, _ = cache.get("VUAG 的费率是多少？", mode="fast", lang="en")
    assert miss is None
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1


def test_critic_citation_grounding_detects_fabricated_numbers():
    raw_data = {
        "task_0_news_rag": {
            "hits": [
                {"citation": "[1]", "title": "Doc 1"},
                {"citation": "[2]", "title": "Doc 2"},
            ]
        }
    }
    assert check_citations("根据 [1] 和 [2]，NVDA 业绩强劲。", raw_data) == []
    issues = check_citations("根据 [1] 和 [5]，NVDA 业绩强劲。", raw_data)
    assert len(issues) == 1
    assert "[5]" in issues[0]


def test_rag_api_endpoints_and_semantic_cache_hit():
    retriever = _make_light_retriever()
    cache = SemanticCache(embedder=retriever.embedder, similarity_threshold=0.92, ttl_seconds=120)
    app = create_app(
        db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"),
        retriever=retriever,
        semantic_cache=cache,
    )
    fake_poll = {"polled_at": "2026-06-01T10:00:00+00:00", "data": {"VUAG": {"daily_change_pct": 0.5}}}

    with (
        patch("fundpilot.api.server.get_fresh_or_poll", return_value=fake_poll),
        patch(
            "fundpilot.agent.event_agent.EventAgent.answer_user_question",
            return_value={"ai_text": "VUAG TER is 0.07% [1]."},
        ) as mock_llm,
        TestClient(app) as client,
    ):
        stats = client.get("/api/rag/stats").json()
        assert stats["retriever"]["doc_count"] >= 10

        search = client.get("/api/rag/search", params={"q": "XDWD swap", "mode": "hybrid_rerank"})
        assert search.status_code == 200
        assert search.json()["hits"][0]["ticker"] == "XDWD"

        ingest = client.post("/api/rag/ingest", json={"include_news": False, "save_index": False})
        assert ingest.status_code == 200
        assert ingest.json()["documents_indexed"] >= 10

        # First ask invokes LLM, second identical ask hits SemanticCache without calling LLM
        r1 = client.post("/api/ask", json={"question": "VUAG 的费率是多少？", "lang": "zh", "mode": "fast"})
        assert r1.status_code == 200
        assert r1.json()["cache_hit"] is False
        assert mock_llm.call_count == 1

        r2 = client.post("/api/ask", json={"question": "VUAG 的费率是多少？", "lang": "zh", "mode": "fast"})
        assert r2.status_code == 200
        assert r2.json()["cache_hit"] is True
        assert mock_llm.call_count == 1


def test_rag_ablation_eval_runs_cleanly():
    from evals.rag_eval import run_rag_ablation

    res = run_rag_ablation(backend="light", top_k=5, warmup_rounds=0)
    assert res["query_count"] == 40
    assert res["modes"]["hybrid_rerank"]["recall_at_5"] >= 0.85
    assert res["modes"]["hybrid_rerank"]["precision_at_1"] >= 0.75
    assert res["abstention"]["ood_abstention_acc"] >= 0.80


def test_vector_store_save_load_and_filtered_search(tmp_path: Path):
    import numpy as np

    from fundpilot.rag.vector_store import create_vector_store

    store = create_vector_store(dim=4, prefer_faiss=True)
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.7071, 0.7071, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.build(vecs)
    assert store.size == 3

    top = store.search_top_k(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert top[0][0] == 0

    filtered = store.search_top_k(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2, eligible_indices=[1, 2]
    )
    assert filtered[0][0] == 2

    store.save(tmp_path)
    store2 = create_vector_store(dim=4, prefer_faiss=True)
    assert store2.load(tmp_path) is True
    assert store2.size == 3


def test_refresh_invalidates_semantic_cache_and_monitor_persists_db():
    import asyncio

    from fundpilot.db.repository import FundPilotRepository
    from fundpilot.monitor.loop import persist_monitor_cycle

    retriever = _make_light_retriever()
    cache = SemanticCache(embedder=retriever.embedder, similarity_threshold=0.92, ttl_seconds=120)
    db = DatabaseManager("sqlite+aiosqlite:///:memory:")
    app = create_app(db_manager=db, retriever=retriever, semantic_cache=cache)

    fake_poll = {"polled_at": "2026-06-01T10:00:00+00:00", "data": {"VUAG": {"latest_price": 95.0, "daily_change_pct": 1.2}}}
    cache.put("VUAG 今天多少钱？", {"ai_text": "旧缓存", "mode": "fast"}, mode="fast", lang="zh")
    assert cache.stats()["entries"] == 1

    with (
        patch("fundpilot.api.server.poll_once", return_value=fake_poll),
        TestClient(app) as client,
    ):
        resp = client.post("/api/refresh")
        assert resp.status_code == 200
        assert cache.stats()["entries"] == 0

    # Verify monitor loop DB persistence helper
    db2 = DatabaseManager("sqlite+aiosqlite:///:memory:")
    snap_n, alert_n = persist_monitor_cycle(
        fake_poll,
        [{"event_type": "daily_move", "severity": "medium", "ticker": "VUAG", "title": "move", "message": "ok"}],
        db_manager=db2,
    )
    assert snap_n == 1
    assert alert_n == 1

    async def _check():
        repo = FundPilotRepository(db2)
        assert len(await repo.list_recent_alerts(limit=10)) == 1
        await db2.close()

    asyncio.run(_check())

