"""Dense text embedders supporting RTX CUDA FP16 batching and lightweight CPU fallback."""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod

import numpy as np

from fundpilot.config import get_embed_model_name, get_rag_backend
from fundpilot.rag.bm25 import tokenize_financial

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Abstract dense embedder producing L2-normalized float32 embeddings."""

    name: str = "base"
    device: str = "cpu"
    dim: int = 384

    @abstractmethod
    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Encode texts into an L2-normalized float32 matrix of shape (N, D)."""

    def unload(self) -> None:
        """Release optional GPU VRAM when idle (important for 8 GB VRAM budgets)."""
        logger.debug("Embedder %s unload (no-op)", self.name)


class HashingDenseEmbedder(BaseEmbedder):
    """Deterministic char/token feature-hashing embedder (zero external model downloads).

    Combines financial token hashing + char 3-gram hashing into a compact L2-normalized vector,
    providing instant offline dense retrieval for unit tests and lightweight deployments.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"
        self.device = "cpu"

    def _features(self, text: str) -> list[tuple[str, float]]:
        feats: list[tuple[str, float]] = []
        for tok in tokenize_financial(text):
            feats.append((f"t:{tok}", 2.0))
        cleaned = text.lower().strip()
        for n in (2, 3):
            for i in range(max(0, len(cleaned) - n + 1)):
                gram = cleaned[i : i + n]
                if gram.strip():
                    feats.append((f"g{n}:{gram}", 0.5))
        return feats

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for feat, weight in self._features(text):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest[:4], "little")
                bucket = val % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * weight

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (mat / norms).astype(np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Neural dense embedder using SentenceTransformers with CUDA FP16 batching & VRAM release."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        prefer_cuda: bool = True,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name or get_embed_model_name()
        self.name = self.model_name
        self._prefer_cuda = prefer_cuda
        self._use_fp16 = use_fp16
        self._model = None
        self.device = self._detect_device()
        self.dim = 512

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
        from sentence_transformers import SentenceTransformer

        self.device = self._detect_device()
        model_kwargs = {}
        if self.device == "cuda" and self._use_fp16:
            model_kwargs["torch_dtype"] = torch.float16

        logger.info("Loading embedding model %s on %s", self.model_name, self.device)
        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
            model_kwargs=model_kwargs or None,
        )
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        dim = dim_fn() if callable(dim_fn) else None
        if dim:
            self.dim = int(dim)

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._ensure_loaded()
        assert self._model is not None
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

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


def create_embedder(backend: str | None = None) -> BaseEmbedder:
    """Factory creating a neural CUDA/CPU embedder when available or lightweight hashing fallback."""
    mode = (backend or get_rag_backend()).lower()
    if mode == "light":
        return HashingDenseEmbedder()

    if mode in ("auto", "neural"):
        try:
            import sentence_transformers  # noqa: F401

            return SentenceTransformerEmbedder()
        except ImportError:
            if mode == "neural":
                raise RuntimeError(
                    "sentence-transformers is required for neural RAG backend. "
                    "Install optional dependency: pip install 'fundpilot[rag]'"
                ) from None
            logger.info("sentence-transformers not installed; falling back to HashingDenseEmbedder")

    return HashingDenseEmbedder()
