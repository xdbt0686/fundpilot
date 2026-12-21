"""v3 Semantic Intent Classifier: Dense Embeddings + PyTorch AMP Head + Entropy OOD Detection."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np

from fundpilot.ml.model import ID2LABEL, LABEL2ID, LABELS
from fundpilot.rag.embedder import BaseEmbedder, create_embedder

logger = logging.getLogger(__name__)


def _build_head(input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.25):
    import torch.nn as nn

    class SemanticIntentHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(input_dim)
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden_dim, num_classes)

        def forward(self, x):
            h = self.drop(self.act(self.fc1(self.norm(x))))
            return self.fc2(h)

    return SemanticIntentHead()


class SemanticIntentClassifier:
    """v3 intent classifier pairing dense semantic embeddings with an AMP-trained PyTorch head."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        *,
        hidden_dim: int = 128,
        ood_conf_threshold: float = 0.55,
        ood_entropy_threshold: float = 0.72,
    ) -> None:
        self.embedder = embedder or create_embedder()
        self.hidden_dim = hidden_dim
        self.ood_conf_threshold = ood_conf_threshold
        self.ood_entropy_threshold = ood_entropy_threshold
        self._head: Any = None
        self._device: str = "cpu"

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        *,
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train classification head over dense embeddings using CUDA AMP when available."""
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device.type
        use_amp = device.type == "cuda"

        t0 = time.perf_counter()
        x_np = self.embedder.encode(texts, batch_size=64)
        y_np = np.array([LABEL2ID[lbl] for lbl in labels], dtype=np.int64)

        x_tensor = torch.tensor(x_np, dtype=torch.float32)
        y_tensor = torch.tensor(y_np, dtype=torch.long)
        loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)

        head = _build_head(x_np.shape[1], self.hidden_dim, len(LABELS)).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        head.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = head(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

        head.eval()
        self._head = head
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "device": self._device,
            "use_amp": use_amp,
            "input_dim": int(x_np.shape[1]),
            "train_samples": len(texts),
            "train_ms": round(elapsed_ms, 1),
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict (intent, confidence, normalized_entropy, is_ood) for a batch of texts."""
        if self._head is None:
            raise RuntimeError("SemanticIntentClassifier has not been fitted yet")
        import torch
        import torch.nn.functional as F

        device = torch.device(self._device)
        x_np = self.embedder.encode(texts, batch_size=64)
        x_tensor = torch.tensor(x_np, dtype=torch.float32, device=device)

        max_entropy = math.log(len(LABELS))
        with torch.no_grad():
            logits = self._head(x_tensor)
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        outputs: list[dict[str, Any]] = []
        for row in probs:
            idx = int(np.argmax(row))
            conf = float(row[idx])
            entropy = float(-np.sum(row * np.log(np.clip(row, 1e-12, 1.0))))
            norm_entropy = entropy / max_entropy
            is_ood = conf < self.ood_conf_threshold or norm_entropy > self.ood_entropy_threshold
            outputs.append(
                {
                    "intent": ID2LABEL[idx],
                    "confidence": round(conf, 4),
                    "normalized_entropy": round(norm_entropy, 4),
                    "is_ood": is_ood,
                }
            )
        return outputs

    def predict(self, text: str) -> dict[str, Any]:
        return self.predict_batch([text])[0]
