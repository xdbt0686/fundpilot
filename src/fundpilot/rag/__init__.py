"""Financial multi-source Hybrid RAG subsystem (BM25 + Dense + RRF + Reranker + SemanticCache)."""

from __future__ import annotations

from fundpilot.rag.bm25 import BM25Index, tokenize_financial
from fundpilot.rag.chunker import RagChunk, SourceDocument, chunk_document, make_doc_id
from fundpilot.rag.embedder import (
    BaseEmbedder,
    HashingDenseEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
)
from fundpilot.rag.ingest import (
    build_etf_profile_documents,
    fetch_ticker_news,
    fetch_watchlist_news,
    load_local_markdown_documents,
)
from fundpilot.rag.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    LexicalOverlapReranker,
    create_reranker,
)
from fundpilot.rag.retriever import (
    HybridRetriever,
    RetrievalMode,
    RetrievalResult,
    SearchHit,
    get_retriever,
    reset_retriever,
)
from fundpilot.rag.semantic_cache import SemanticCache
from fundpilot.rag.vector_store import (
    BaseVectorStore,
    FaissVectorStore,
    NumpyVectorStore,
    create_vector_store,
)

__all__ = [
    "BM25Index",
    "BaseEmbedder",
    "BaseReranker",
    "BaseVectorStore",
    "CrossEncoderReranker",
    "FaissVectorStore",
    "HashingDenseEmbedder",
    "HybridRetriever",
    "LexicalOverlapReranker",
    "NumpyVectorStore",
    "RagChunk",
    "RetrievalMode",
    "RetrievalResult",
    "SearchHit",
    "SemanticCache",
    "SentenceTransformerEmbedder",
    "SourceDocument",
    "build_etf_profile_documents",
    "chunk_document",
    "create_embedder",
    "create_reranker",
    "create_vector_store",
    "fetch_ticker_news",
    "fetch_watchlist_news",
    "get_retriever",
    "load_local_markdown_documents",
    "make_doc_id",
    "reset_retriever",
    "tokenize_financial",
]
