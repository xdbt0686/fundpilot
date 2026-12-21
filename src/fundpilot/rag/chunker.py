"""Structure-aware document models and chunker for financial news and ETF factsheets."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class SourceDocument:
    """Normalized source document prior to chunking."""

    doc_id: str
    title: str
    content: str
    source: str
    ticker: str | None = None
    url: str = ""
    published_at: str | None = None  # ISO-8601 UTC string


@dataclass
class RagChunk:
    """Searchable text chunk carrying provenance metadata for citation grounding."""

    chunk_id: str
    doc_id: str
    ticker: str | None
    title: str
    source: str
    url: str
    published_at: str | None
    text: str
    chunk_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "ticker": self.ticker,
            "title": self.title,
            "source": self.source,
            "url": self.url,
            "published_at": self.published_at,
            "text": self.text,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RagChunk:
        return cls(
            chunk_id=str(raw["chunk_id"]),
            doc_id=str(raw["doc_id"]),
            ticker=raw.get("ticker"),
            title=str(raw.get("title", "")),
            source=str(raw.get("source", "")),
            url=str(raw.get("url", "")),
            published_at=raw.get("published_at"),
            text=str(raw.get("text", "")),
            chunk_index=int(raw.get("chunk_index", 0)),
        )


_HEADING_SPLIT_RE = re.compile(r"\n(?=#{1,4}\s+)|\n{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?;；])\s+")


def make_doc_id(source: str, title: str, url: str = "") -> str:
    seed = f"{source}|{title.strip()}|{url.strip()}".encode()
    return hashlib.sha1(seed).hexdigest()[:16]


def _split_long_block(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Hard sliding window fallback for punctuation-free long strings
        step = max(1, max_chars - overlap)
        return [text[i : i + max_chars].strip() for i in range(0, len(text), step)]

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip() if current else sent
        else:
            if current:
                chunks.append(current)
            if len(sent) > max_chars:
                step = max(1, max_chars - overlap)
                chunks.extend(sent[i : i + max_chars].strip() for i in range(0, len(sent), step))
                current = ""
            else:
                tail = current[-overlap:].strip() if (overlap > 0 and current) else ""
                current = f"{tail} {sent}".strip() if tail else sent

    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    doc: SourceDocument,
    *,
    max_chars: int = 450,
    overlap: int = 60,
) -> list[RagChunk]:
    """Split a SourceDocument along Markdown heading/paragraph boundaries with overlap."""
    raw_body = (doc.content or "").strip()
    if not raw_body:
        raw_body = doc.title.strip()
    if not raw_body:
        return []

    blocks = [b.strip() for b in _HEADING_SPLIT_RE.split(raw_body) if b.strip()]
    pieces: list[str] = []
    buffer = ""

    for block in blocks:
        if len(block) > max_chars:
            if buffer:
                pieces.append(buffer)
                buffer = ""
            pieces.extend(_split_long_block(block, max_chars=max_chars, overlap=overlap))
            continue

        candidate = f"{buffer}\n\n{block}" if buffer else block
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                pieces.append(buffer)
            buffer = block

    if buffer:
        pieces.append(buffer)

    prefix = f"[{doc.ticker}] {doc.title}\n" if doc.ticker else (f"{doc.title}\n" if doc.title else "")
    chunks: list[RagChunk] = []
    for idx, piece in enumerate(pieces):
        full_text = f"{prefix}{piece}".strip() if (prefix and not piece.startswith(doc.title)) else piece
        chunks.append(
            RagChunk(
                chunk_id=f"{doc.doc_id}:{idx}",
                doc_id=doc.doc_id,
                ticker=doc.ticker.upper().strip() if doc.ticker else None,
                title=doc.title,
                source=doc.source,
                url=doc.url,
                published_at=doc.published_at,
                text=full_text,
                chunk_index=idx,
            )
        )
    return chunks
