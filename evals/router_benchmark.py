"""Intent Router Evolution Benchmark: v1 Regex vs v2 Char n-gram MLP vs v3 Semantic AMP + OOD.

Run:
    python evals/router_benchmark.py --backend neural --append-report
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fundpilot.ml.dataset_gen import build_stratified_splits  # noqa: E402
from fundpilot.ml.model import (  # noqa: E402
    DEFAULT_EMBED_DIM,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_NGRAM_SIZES,
    LABEL2ID,
    LABELS,
    build_vocab,
    create_intent_mlp,
    encode_ngrams,
)
from fundpilot.ml.router import rule_based_intent  # noqa: E402
from fundpilot.ml.semantic_classifier import SemanticIntentClassifier  # noqa: E402
from fundpilot.rag.embedder import create_embedder  # noqa: E402

OOD_INTENT_QUERIES: list[str] = [
    "帮我写一首关于春天的五言绝句",
    "今天北京适合穿什么衣服出门？",
    "Python 怎么用 asyncio 写一个 TCP 服务器？",
    "Recommend a good Italian restaurant in London",
    "怎么治疗轻微感冒发烧？",
    "Explain Newton's second law of motion",
    "明天世界杯决赛几点开球？",
    "Translate 'good morning' to Japanese",
    "红烧肉怎么做比较软烂入味？",
    "How do I center a div in CSS Flexbox?",
]


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1s: list[float] = []
    for label in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def _eval_v1_regex(test_data: list[dict[str, str]]) -> dict[str, Any]:
    y_true = [ex["label"] for ex in test_data]
    y_pred: list[str] = []
    latencies: list[float] = []
    for ex in test_data:
        t0 = time.perf_counter()
        y_pred.append(rule_based_intent(ex["text"]))
        latencies.append((time.perf_counter() - t0) * 1000.0)
    acc = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / len(y_true)
    return {
        "name": "v1: Regex Baseline",
        "accuracy": round(acc, 4),
        "macro_f1": _macro_f1(y_true, y_pred),
        "ood_detection": None,
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
    }


def _eval_v2_ngram_mlp(
    train_data: list[dict[str, str]],
    test_data: list[dict[str, str]],
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(42)
    vocab = build_vocab((ex["text"] for ex in train_data), sizes=DEFAULT_NGRAM_SIZES)

    class _DS(Dataset):
        def __init__(self, rows: list[dict[str, str]]) -> None:
            self.items = [
                (encode_ngrams(r["text"], vocab, DEFAULT_NGRAM_SIZES) or [1], LABEL2ID[r["label"]])
                for r in rows
            ]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            ids, lbl = self.items[idx]
            return torch.tensor(ids, dtype=torch.long), lbl

    def _collate(batch):
        xs, ys = zip(*batch, strict=False)
        max_len = max(t.size(0) for t in xs)
        padded = torch.zeros(len(xs), max_len, dtype=torch.long)
        for i, t in enumerate(xs):
            padded[i, : t.size(0)] = t
        return padded, torch.tensor(ys, dtype=torch.long)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(_DS(train_data), batch_size=32, shuffle=True, collate_fn=_collate)
    model = create_intent_mlp(len(vocab), DEFAULT_EMBED_DIM, DEFAULT_HIDDEN_DIM, len(LABELS), dropout=0.3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.5)
    crit = nn.CrossEntropyLoss()

    model.train()
    for _ in range(40):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    # Evaluate single-query inference on CPU (typical low-latency serving)
    model_cpu = model.to("cpu")
    y_true = [ex["label"] for ex in test_data]
    y_pred: list[str] = []
    latencies: list[float] = []
    for ex in test_data:
        t0 = time.perf_counter()
        ids = encode_ngrams(ex["text"], vocab, DEFAULT_NGRAM_SIZES) or [1]
        with torch.no_grad():
            probs = F.softmax(model_cpu(torch.tensor([ids], dtype=torch.long)), dim=-1)[0]
            idx = int(probs.argmax().item())
        latencies.append((time.perf_counter() - t0) * 1000.0)
        y_pred.append(LABELS[idx])

    ood_caught = 0
    for q in OOD_INTENT_QUERIES:
        ids = encode_ngrams(q, vocab, DEFAULT_NGRAM_SIZES) or [1]
        with torch.no_grad():
            probs = F.softmax(model_cpu(torch.tensor([ids], dtype=torch.long)), dim=-1)[0]
            if float(probs.max().item()) < 0.60:
                ood_caught += 1

    acc = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / len(y_true)
    return {
        "name": "v2: Char n-gram MLP",
        "accuracy": round(acc, 4),
        "macro_f1": _macro_f1(y_true, y_pred),
        "ood_detection": round(ood_caught / len(OOD_INTENT_QUERIES), 4),
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
    }


def _eval_v3_semantic(
    train_data: list[dict[str, str]],
    test_data: list[dict[str, str]],
    backend: str,
) -> dict[str, Any]:
    embedder = create_embedder(backend)
    clf = SemanticIntentClassifier(embedder=embedder, ood_conf_threshold=0.62, ood_entropy_threshold=0.68)
    fit_info = clf.fit(
        [ex["text"] for ex in train_data],
        [ex["label"] for ex in train_data],
        epochs=35,
    )
    # Warm-up
    clf.predict(test_data[0]["text"])

    y_true = [ex["label"] for ex in test_data]
    y_pred: list[str] = []
    latencies: list[float] = []
    for ex in test_data:
        t0 = time.perf_counter()
        out = clf.predict(ex["text"])
        latencies.append((time.perf_counter() - t0) * 1000.0)
        y_pred.append(out["intent"])

    ood_preds = clf.predict_batch(OOD_INTENT_QUERIES)
    ood_caught = sum(1 for p in ood_preds if p["is_ood"])
    acc = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / len(y_true)
    embedder_label = f"{embedder.name} ({embedder.device})"
    embedder.unload()

    return {
        "name": f"v3: Semantic AMP + OOD [{embedder_label}]",
        "accuracy": round(acc, 4),
        "macro_f1": _macro_f1(y_true, y_pred),
        "ood_detection": round(ood_caught / len(OOD_INTENT_QUERIES), 4),
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "train_info": fit_info,
    }


def run_router_benchmark(backend: str = "auto") -> dict[str, Any]:
    train_data, test_data = build_stratified_splits(train_ratio=0.85, seed=42)
    rows = [
        _eval_v1_regex(test_data),
        _eval_v2_ngram_mlp(train_data, test_data),
        _eval_v3_semantic(train_data, test_data, backend=backend),
    ]
    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_size": len(train_data),
        "test_size": len(test_data),
        "ood_size": len(OOD_INTENT_QUERIES),
        "rows": rows,
    }


def render_markdown_section(res: dict[str, Any]) -> str:
    lines = [
        "## M3.2 — Intent Router Algorithm Evolution (v1 → v2 → v3)",
        "",
        f"- **Evaluated at (UTC)**: `{res['evaluated_at']}`",
        f"- **Stratified Split**: Train={res['train_size']} · Test={res['test_size']} · OOD={res['ood_size']}",
        "",
        "| Model Generation | Test Accuracy | Macro-F1 | OOD Detection | Single-Query P99 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in res["rows"]:
        ood_str = f"{r['ood_detection']:.1%}" if r["ood_detection"] is not None else "N/A"
        lines.append(
            f"| {r['name']} | **{r['accuracy']:.1%}** | {r['macro_f1']:.4f} | {ood_str} | {r['p99_ms']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _upsert_benchmark_section(report_path: Path, marker: str, section_md: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else "# FundPilot Benchmarks & Ablation Reports\n\n"
    if marker in existing:
        head, tail = existing.split(marker, 1)
        next_h2 = tail.find("\n## ")
        remainder = tail[next_h2 + 1 :] if next_h2 != -1 else ""
        updated = head.rstrip() + "\n\n" + section_md.strip() + ("\n\n" + remainder.lstrip() if remainder else "\n")
    else:
        updated = existing.rstrip() + "\n\n" + section_md.strip() + "\n"
    report_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FundPilot v1/v2/v3 intent router benchmark.")
    parser.add_argument("--backend", choices=("auto", "light", "neural"), default="auto")
    parser.add_argument("--append-report", action="store_true")
    args = parser.parse_args()

    res = run_router_benchmark(backend=args.backend)
    md = render_markdown_section(res)
    print(md)
    if args.append_report:
        out = ROOT_DIR / "docs" / "BENCHMARKS.md"
        _upsert_benchmark_section(out, "## M3.2 — Intent Router", md)
        print(f"Updated report -> {out}")


if __name__ == "__main__":
    main()
