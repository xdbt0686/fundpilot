"""Train the PyTorch character n-gram MLP intent classifier."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fundpilot.config import DATA_DIR, INTENT_MODEL_DIR
from fundpilot.ml.dataset_gen import generate_training_files
from fundpilot.ml.model import (
    DEFAULT_EMBED_DIM,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_NGRAM_SIZES,
    DEFAULT_VOCAB_SIZE,
    LABEL2ID,
    LABELS,
    build_vocab,
    create_intent_mlp,
    encode_ngrams,
)
from fundpilot.ml.router import rule_based_intent

DROPOUT = 0.3
EPOCHS = 40
BATCH_SIZE = 32
LR = 2e-3


def _load_jsonl(path: Path) -> list[dict[str, str]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _eval_rule_based_baseline(examples: list[dict[str, str]]) -> float:
    """Evaluate the pure regex baseline (fixes previous bug that evaluated ML instead)."""
    if not examples:
        return 0.0
    correct = sum(1 for ex in examples if rule_based_intent(ex["text"]) == ex["label"])
    acc = correct / len(examples)
    print(f"Regex baseline accuracy: {correct}/{len(examples)} ({acc:.1%})")
    return acc


def train_intent_model(
    data_dir: Path = DATA_DIR,
    model_dir: Path = INTENT_MODEL_DIR,
    epochs: int = EPOCHS,
    regenerate_data: bool = False,
) -> dict[str, Any]:
    """Train and persist the intent classifier model, vocabulary, and metadata."""
    try:
        import torch
        from torch import nn, optim
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to train the intent classifier. "
            "Install optional dependency: pip install 'fundpilot[ml]'"
        ) from exc

    train_path = data_dir / "intent_train.jsonl"
    test_path = data_dir / "intent_test.jsonl"
    if regenerate_data or not train_path.exists():
        generate_training_files(data_dir)

    train_data = _load_jsonl(train_path)
    test_data = _load_jsonl(test_path) if test_path.exists() else []
    print(f"Train: {len(train_data)} examples | Test: {len(test_data)} examples")

    vocab = build_vocab(
        (ex["text"] for ex in train_data),
        sizes=DEFAULT_NGRAM_SIZES,
        max_size=DEFAULT_VOCAB_SIZE,
    )
    print(f"Vocabulary size: {len(vocab)}")

    class _IntentDataset(Dataset):
        def __init__(self, examples: list[dict[str, str]]) -> None:
            self.rows = [
                (encode_ngrams(ex["text"], vocab, DEFAULT_NGRAM_SIZES), LABEL2ID[ex["label"]])
                for ex in examples
            ]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
            ids, label = self.rows[idx]
            return torch.tensor(ids or [1], dtype=torch.long), label

    def _collate(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        texts, labels = zip(*batch, strict=False)
        max_len = max(t.size(0) for t in texts)
        padded = torch.zeros(len(texts), max_len, dtype=torch.long)
        for i, tensor in enumerate(texts):
            padded[i, : tensor.size(0)] = tensor
        return padded, torch.tensor(labels, dtype=torch.long)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader = DataLoader(
        _IntentDataset(train_data), batch_size=BATCH_SIZE, shuffle=True, collate_fn=_collate
    )
    test_loader = (
        DataLoader(_IntentDataset(test_data), batch_size=BATCH_SIZE, shuffle=False, collate_fn=_collate)
        if test_data
        else None
    )

    model = create_intent_mlp(
        vocab_size=len(vocab),
        embed_dim=DEFAULT_EMBED_DIM,
        hidden_dim=DEFAULT_HIDDEN_DIM,
        num_classes=len(LABELS),
        dropout=DROPOUT,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    def _evaluate(loader: DataLoader) -> float:
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=-1)
                correct += int((preds == y).sum().item())
                total += int(y.size(0))
        model.train()
        return correct / total if total else 0.0

    started = time.time()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            msg = f"Epoch {epoch:02d}/{epochs}  loss={total_loss:.4f}"
            if test_loader:
                msg += f"  test_acc={_evaluate(test_loader):.1%}"
            print(msg)

    elapsed = time.time() - started
    train_acc = _evaluate(train_loader)
    test_acc = _evaluate(test_loader) if test_loader else None

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8"
    )
    torch.save(model.state_dict(), model_dir / "model.pt")

    meta: dict[str, Any] = {
        "labels": LABELS,
        "label2id": LABEL2ID,
        "vocab_size": len(vocab),
        "embed_dim": DEFAULT_EMBED_DIM,
        "hidden_dim": DEFAULT_HIDDEN_DIM,
        "ngram_sizes": DEFAULT_NGRAM_SIZES,
        "train_acc": round(train_acc, 4),
        "test_acc": round(test_acc, 4) if test_acc is not None else None,
        "train_size": len(train_data),
        "test_size": len(test_data),
        "elapsed_sec": round(elapsed, 2),
    }
    (model_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Done in {elapsed:.1f}s | Train={train_acc:.1%} | Test={test_acc:.1%}" if test_acc is not None else f"Done in {elapsed:.1f}s")
    print(f"Saved model -> {model_dir}")
    _eval_rule_based_baseline(test_data if test_data else train_data)
    return meta


if __name__ == "__main__":
    train_intent_model()
