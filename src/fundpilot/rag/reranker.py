"""Second-stage rerankers: Cross-Encoder (CUDA FP16) with lightweight lexical fallback."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from fundpilot.config import get_rag_backend, get_rerank_model_name
from fundpilot.rag.bm25 import tokenize_financial
from fundpilot.rag.chunker import RagChunk

logger = logging.getLogger(__name__)


class BaseReranker(ABC):
    """Scores (query, chunk) pairs to refine first-stage retrieval ranking."""

    name: str = "base"
    device: str = "cpu"

    @abstractmethod
    def score(self, query: str, chunks: list[RagChunk]) -> list[float]:
        """Return relevance scores aligned with chunks."""

    def unload(self) -> None:
        """Release optional GPU VRAM when idle."""
        logger.debug("Reranker %s unload (no-op)", self.name)


class LexicalOverlapReranker(BaseReranker):
    """Fast deterministic reranker scoring exact ticker match, title coverage, and token recall."""

    name = "lexical-overlap-reranker"
    device = "cpu"

    def score(self, query: str, chunks: list[RagChunk]) -> list[float]:
        q_tokens = set(tokenize_financial(query))
        q_upper = query.upper()
        if not q_tokens:
            return [0.0] * len(chunks)

        scores: list[float] = []
        for chunk in chunks:
            doc_tokens = set(tokenize_financial(chunk.text))
            title_tokens = set(tokenize_financial(chunk.title))

            coverage = len(q_tokens & doc_tokens) / len(q_tokens)
            title_hit = len(q_tokens & title_tokens) / len(q_tokens)
            ticker_bonus = 0.35 if (chunk.ticker and chunk.ticker in q_upper) else 0.0
            exact_phrase = 0.25 if query.strip().lower() in chunk.text.lower() else 0.0

            scores.append(round(0.55 * coverage + 0.25 * title_hit + ticker_bonus + exact_phrase, 6))
        return scores


class CrossEncoderReranker(BaseReranker):
    """Neural Cross-Encoder reranker (e.g. bge-reranker-base) with CUDA FP16 support."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        prefer_cuda: bool = True,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name or get_rerank_model_name()
        self.name = self.model_name
        self._prefer_cuda = prefer_cuda
        self._use_fp16 = use_fp16
        self._model = None
        self.device = self._detect_device()

    def _detect_device(self) -> str:
        if not self._prefer_cuda:
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from sentence_transformers import CrossEncoder

        self.device = self._detect_device()
        model_kwargs = {}
        if self.device == "cuda" and self._use_fp16:
            model_kwargs["dtype"] = torch.float16

        logger.info("Loading CrossEncoder reranker %s on %s", self.model_name, self.device)
        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
            model_kwargs=model_kwargs or None,
        )

    def score(self, query: str, chunks: list[RagChunk]) -> list[float]:
        if not chunks:
            return []
        self._ensure_loaded()
        assert self._model is not None
        import torch

        pairs = [(query, chunk.text) for chunk in chunks]
        raw = self._model.predict(
            pairs,
            activation_fn=torch.nn.Sigmoid(),
            show_progress_bar=False,
        )
        return [float(x) for x in raw]

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def create_reranker(backend: str | None = None) -> BaseReranker:
    mode = (backend or get_rag_backend()).lower()
    if mode == "light":
        return LexicalOverlapReranker()

    if mode in ("auto", "neural"):
        try:
            import sentence_transformers  # noqa: F401

            return CrossEncoderReranker()
        except ImportError:
            if mode == "neural":
                raise RuntimeError(
                    "sentence-transformers is required for neural reranker. "
                    "Install optional dependency: pip install 'fundpilot[rag]'"
                ) from None
            logger.info("sentence-transformers not installed; falling back to LexicalOverlapReranker")

    return LexicalOverlapReranker()
