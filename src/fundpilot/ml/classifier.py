"""Thread-safe PyTorch inference wrapper for the FundPilot intent classifier."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from fundpilot.config import INTENT_MODEL_DIR
from fundpilot.ml.model import DEFAULT_NGRAM_SIZES, create_intent_mlp, encode_ngrams

logger = logging.getLogger(__name__)

_INSTANCE: IntentClassifier | None = None
_LOCK = threading.Lock()


class IntentClassifier:
    """Loads a trained PyTorch n-gram MLP from disk; degrades cleanly when unavailable."""

    def __init__(self, model_dir: Path = INTENT_MODEL_DIR) -> None:
        self.model_dir = model_dir
        self.available: bool = False
        self._model: Any = None
        self._vocab: dict[str, int] = {}
        self._labels: list[str] = []
        self._ngram_sizes: list[int] = list(DEFAULT_NGRAM_SIZES)
        self._load()

    def _load(self) -> None:
        model_pt = self.model_dir / "model.pt"
        vocab_f = self.model_dir / "vocab.json"
        meta_f = self.model_dir / "meta.json"

        if not (model_pt.exists() and vocab_f.exists() and meta_f.exists()):
            logger.debug("Intent model artifacts missing in %s — using regex fallback", self.model_dir)
            return

        try:
            import torch

            self._vocab = json.loads(vocab_f.read_text(encoding="utf-8"))
            meta = json.loads(meta_f.read_text(encoding="utf-8"))

            self._labels = list(meta["labels"])
            self._ngram_sizes = list(meta.get("ngram_sizes", DEFAULT_NGRAM_SIZES))

            model = create_intent_mlp(
                vocab_size=int(meta["vocab_size"]),
                embed_dim=int(meta["embed_dim"]),
                hidden_dim=int(meta["hidden_dim"]),
                num_classes=len(self._labels),
                dropout=0.0,
            )
            state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()

            self._model = model
            self.available = True
            logger.info(
                "IntentClassifier loaded from %s (test_acc=%.1f%%)",
                self.model_dir,
                float(meta.get("test_acc") or 0.0) * 100.0,
            )
        except Exception as exc:
            logger.warning("Failed to load IntentClassifier: %s", exc)
            self.available = False

    def predict(self, text: str) -> tuple[str, float]:
        """Return (intent_label, confidence)."""
        if not self.available or self._model is None:
            raise RuntimeError("IntentClassifier is not available")

        import torch
        import torch.nn.functional as F

        ids = encode_ngrams(text, self._vocab, self._ngram_sizes)
        if not ids:
            return self._labels[-1], 0.0

        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits = self._model(x)
            probs = F.softmax(logits, dim=-1)[0]
            idx = int(probs.argmax().item())
        return self._labels[idx], float(probs[idx].item())


def get_classifier(reload: bool = False) -> IntentClassifier:
    """Return the process-wide cached IntentClassifier instance."""
    global _INSTANCE
    with _LOCK:
        if _INSTANCE is None or reload:
            _INSTANCE = IntentClassifier()
        return _INSTANCE
