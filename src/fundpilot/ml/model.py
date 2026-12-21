"""Shared character n-gram feature extractor and PyTorch MLP architecture."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

LABELS: list[str] = ["overlap", "compare", "portfolio", "ask"]
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}

DEFAULT_NGRAM_SIZES: list[int] = [1, 2, 3]
DEFAULT_VOCAB_SIZE: int = 8000
DEFAULT_EMBED_DIM: int = 64
DEFAULT_HIDDEN_DIM: int = 128
DEFAULT_MAX_LEN: int = 200


def extract_ngrams(text: str, sizes: Sequence[int] = DEFAULT_NGRAM_SIZES) -> list[str]:
    """Extract lowercased character n-grams from input text."""
    normalized = text.lower().strip()
    ngrams: list[str] = []
    for n in sizes:
        if len(normalized) < n:
            continue
        for i in range(len(normalized) - n + 1):
            ngrams.append(normalized[i : i + n])
    return ngrams


def build_vocab(
    texts: Iterable[str],
    sizes: Sequence[int] = DEFAULT_NGRAM_SIZES,
    max_size: int = DEFAULT_VOCAB_SIZE,
) -> dict[str, int]:
    """Build an n-gram vocabulary capped at max_size with <PAD>=0 and <UNK>=1."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(extract_ngrams(text, sizes))
    vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for token, _ in counter.most_common(max(0, max_size - 2)):
        vocab[token] = len(vocab)
    return vocab


def encode_ngrams(
    text: str,
    vocab: dict[str, int],
    sizes: Sequence[int] = DEFAULT_NGRAM_SIZES,
    max_len: int = DEFAULT_MAX_LEN,
) -> list[int]:
    """Encode input text into padded/truncated vocabulary IDs."""
    unk = vocab.get("<UNK>", 1)
    return [vocab.get(gram, unk) for gram in extract_ngrams(text, sizes)[:max_len]]


def create_intent_mlp(
    vocab_size: int,
    embed_dim: int,
    hidden_dim: int,
    num_classes: int,
    dropout: float = 0.3,
) -> Any:
    """Create the mean-pooled character n-gram MLP model (lazy-imports torch)."""
    import torch
    from torch import nn

    class IntentMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.fc1 = nn.Linear(embed_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden_dim, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mask = (x != 0).float().unsqueeze(-1)
            emb = self.embedding(x)
            pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)
            out = self.fc1(pooled)
            out = self.relu(out)
            out = self.dropout(out)
            return self.fc2(out)

    return IntentMLP()
