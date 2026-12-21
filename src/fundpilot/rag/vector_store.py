"""Vector store abstraction backed by FAISS (IndexFlatIP) with NumPy fallback."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class BaseVectorStore(ABC):
    """Abstract inner-product vector store for L2-normalized float32 embeddings."""

    backend_name: str = "base"

    @property
    @abstractmethod
    def size(self) -> int:
        """Number of indexed vectors."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Vector dimensionality."""

    @abstractmethod
    def build(self, embeddings: np.ndarray) -> None:
        """Replace index contents with L2-normalized float32 embeddings of shape (N, D)."""

    @abstractmethod
    def score_all(self, query_vec: np.ndarray) -> list[float]:
        """Return inner-product similarity scores for all indexed vectors."""

    @abstractmethod
    def search_top_k(
        self,
        query_vec: np.ndarray,
        top_k: int,
        eligible_indices: list[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return top-k (index, score) pairs sorted by descending similarity."""

    @abstractmethod
    def save(self, index_dir: Path) -> None:
        """Persist index files to index_dir."""

    @abstractmethod
    def load(self, index_dir: Path) -> bool:
        """Load persisted index from index_dir; return True on success."""


class NumpyVectorStore(BaseVectorStore):
    """Zero-dependency dense vector store using vectorized NumPy BLAS dot products."""

    backend_name = "numpy"

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim
        self._matrix: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    @property
    def size(self) -> int:
        return int(self._matrix.shape[0])

    @property
    def dim(self) -> int:
        return int(self._matrix.shape[1]) if self._matrix.ndim == 2 else self._dim

    def build(self, embeddings: np.ndarray) -> None:
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {arr.shape}")
        self._matrix = arr
        self._dim = int(arr.shape[1])

    def score_all(self, query_vec: np.ndarray) -> list[float]:
        if self.size == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        sims = self._matrix @ q
        return [float(x) for x in sims.tolist()]

    def search_top_k(
        self,
        query_vec: np.ndarray,
        top_k: int,
        eligible_indices: list[int] | None = None,
    ) -> list[tuple[int, float]]:
        if self.size == 0 or top_k <= 0:
            return []
        scores = self.score_all(query_vec)
        indices = eligible_indices if eligible_indices is not None else list(range(self.size))
        ranked = sorted(indices, key=lambda i: scores[i], reverse=True)[:top_k]
        return [(i, scores[i]) for i in ranked]

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(index_dir / "embeddings.npz", embeddings=self._matrix)

    def load(self, index_dir: Path) -> bool:
        emb_file = index_dir / "embeddings.npz"
        if not emb_file.exists():
            return False
        try:
            arr = np.load(emb_file)["embeddings"].astype(np.float32)
            self.build(arr)
            return True
        except Exception as exc:
            logger.warning("NumpyVectorStore failed to load %s: %s", emb_file, exc)
            return False


class FaissVectorStore(BaseVectorStore):
    """FAISS IndexFlatIP inner-product vector store with native .faiss persistence."""

    backend_name = "faiss"

    def __init__(self, dim: int = 384) -> None:
        import faiss

        self._faiss = faiss
        self._dim = dim
        self._index = faiss.IndexFlatIP(dim)

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    @property
    def dim(self) -> int:
        return int(self._index.d)

    def build(self, embeddings: np.ndarray) -> None:
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {arr.shape}")
        self._dim = int(arr.shape[1])
        self._index = self._faiss.IndexFlatIP(self._dim)
        if arr.shape[0] > 0:
            self._index.add(arr)

    def score_all(self, query_vec: np.ndarray) -> list[float]:
        n = self.size
        if n == 0:
            return []
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        dists, ids = self._index.search(q, n)
        scores = [0.0] * n
        for idx, score in zip(ids[0].tolist(), dists[0].tolist(), strict=True):
            if 0 <= idx < n:
                scores[idx] = float(score)
        return scores

    def search_top_k(
        self,
        query_vec: np.ndarray,
        top_k: int,
        eligible_indices: list[int] | None = None,
    ) -> list[tuple[int, float]]:
        n = self.size
        if n == 0 or top_k <= 0:
            return []
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        k = min(top_k, n)

        if eligible_indices is not None:
            if not eligible_indices:
                return []
            selector = self._faiss.IDSelectorBatch(
                np.ascontiguousarray(eligible_indices, dtype=np.int64)
            )
            params = self._faiss.SearchParameters(sel=selector)
            k = min(top_k, len(eligible_indices))
            dists, ids = self._index.search(q, k, params=params)
        else:
            dists, ids = self._index.search(q, k)

        results: list[tuple[int, float]] = []
        for idx, score in zip(ids[0].tolist(), dists[0].tolist(), strict=True):
            if 0 <= idx < n:
                results.append((idx, float(score)))
        return results

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(index_dir / "index.faiss"))

    def load(self, index_dir: Path) -> bool:
        faiss_file = index_dir / "index.faiss"
        if not faiss_file.exists():
            return False
        try:
            idx = self._faiss.read_index(str(faiss_file))
            self._index = idx
            self._dim = int(idx.d)
            return True
        except Exception as exc:
            logger.warning("FaissVectorStore failed to load %s: %s", faiss_file, exc)
            return False


def create_vector_store(dim: int = 384, prefer_faiss: bool = True) -> BaseVectorStore:
    """Create FaissVectorStore when faiss-cpu is installed; otherwise fall back to NumPy."""
    if prefer_faiss:
        try:
            import faiss  # noqa: F401

            return FaissVectorStore(dim=dim)
        except ImportError:
            logger.debug("faiss not installed; using NumpyVectorStore fallback")
    return NumpyVectorStore(dim=dim)
