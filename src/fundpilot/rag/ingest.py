"""Multi-source financial document ingestion: ETF profiles, local docs, and yfinance news."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yfinance as yf

from fundpilot.config import DOCS_DIR, parse_iso_utc
from fundpilot.data.price_provider import resolve_symbol
from fundpilot.data.static_provider import load_all_etf_profiles
from fundpilot.rag.chunker import SourceDocument, make_doc_id

logger = logging.getLogger(__name__)


def build_etf_profile_documents() -> list[SourceDocument]:
    """Convert static ETF profiles from data/etfs.json into rich bilingual searchable documents."""
    docs: list[SourceDocument] = []
    for profile in load_all_etf_profiles():
        ticker = profile.get("ticker", "").upper().strip()
        if not ticker:
            continue
        name = profile.get("name", ticker)
        em_zh = "包含新兴市场 (EM)" if profile.get("includes_emerging_markets") else "不含新兴市场"
        em_en = "includes emerging markets (EM)" if profile.get("includes_emerging_markets") else "developed/single-market only (no EM)"
        policy = profile.get("distribution_policy", "")
        policy_zh = "累积型 (Accumulating, 股息自动再投资)" if "accum" in policy.lower() else "分红派息型 (Distributing, 定期派息)"
        repl = profile.get("replication_method", "")
        repl_zh = (
            "合成复制 (Synthetic Swap，存在掉期对手方风险 counterparty risk)"
            if "synth" in repl.lower()
            else f"{repl} 实物/抽样复制"
        )

        body = (
            f"{ticker} ({name}) 是由 {profile.get('provider', '')} 发行的 UCITS ETF，"
            f"ISIN 为 {profile.get('isin', '')}，注册地为 {profile.get('fund_domicile', '')}。\n\n"
            f"跟踪指数：{profile.get('index_tracked', '')}；覆盖区域：{profile.get('region_scope', '')}；"
            f"新兴市场敞口：{em_zh}（{em_en}）。\n\n"
            f"年化费率 TER：{profile.get('ter', 0)}%（fee/expense ratio）；"
            f"分红政策：{policy_zh}；复制方式：{repl_zh}；"
            f"基金规模约 {profile.get('fund_size_gbp_m', 0)} 百万英镑 (GBP M)。\n\n"
            f"组合核心定位：{profile.get('core_role', '')}。补充说明：{profile.get('notes', '')}"
        )
        title = f"{ticker} — {name}"
        docs.append(
            SourceDocument(
                doc_id=make_doc_id("etf_profile", title, ticker),
                title=title,
                content=body,
                source="etf_profile",
                ticker=ticker,
                url="",
                published_at=None,  # Evergreen static factsheet (no recency decay penalty)
            )
        )
    return docs


def _extract_pdf_text(path: Path) -> str:
    """Extract page-annotated text from a financial PDF factsheet/report using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.debug("pypdf not installed; skipping PDF file %s", path)
        return ""

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        if not raw:
            continue
        # Normalize excessive horizontal whitespace while preserving line/table rows
        lines = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]
        if lines:
            pages.append(f"## Page {page_idx}\n" + "\n".join(lines))
    return "\n\n".join(pages)


def load_local_markdown_documents(docs_dir: Path = DOCS_DIR) -> list[SourceDocument]:
    """Ingest user-provided Markdown, plain-text, and PDF factsheets from data/docs/."""
    if not docs_dir.exists():
        return []
    docs: list[SourceDocument] = []
    for path in sorted(docs_dir.glob("**/*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            continue
        try:
            text = _extract_pdf_text(path) if suffix == ".pdf" else path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            title = path.stem.replace("_", " ").replace("-", " ").strip()
            mtime_iso = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(
                timespec="seconds"
            )
            source_tag = "local_pdf" if suffix == ".pdf" else "local_doc"
            docs.append(
                SourceDocument(
                    doc_id=make_doc_id(source_tag, str(path.relative_to(docs_dir))),
                    title=title,
                    content=text,
                    source=source_tag,
                    ticker=None,
                    url=str(path),
                    published_at=mtime_iso,
                )
            )
        except Exception as exc:
            logger.warning("Failed reading local doc %s: %s", path, exc)
    return docs


def _parse_yfinance_news_item(ticker: str, item: dict) -> SourceDocument | None:
    """Normalize both legacy and v0.2.50+ yfinance news payloads."""
    content_obj = item.get("content") if isinstance(item.get("content"), dict) else item

    title = str(content_obj.get("title") or "").strip()
    if not title:
        return None

    summary = str(content_obj.get("summary") or content_obj.get("description") or "").strip()
    provider_obj = content_obj.get("provider")
    if isinstance(provider_obj, dict):
        publisher = str(provider_obj.get("displayName") or "Yahoo Finance").strip()
    else:
        publisher = str(content_obj.get("publisher") or "Yahoo Finance").strip()

    canonical = content_obj.get("canonicalUrl")
    if isinstance(canonical, dict):
        url = str(canonical.get("url") or "").strip()
    else:
        url = str(content_obj.get("link") or content_obj.get("url") or "").strip()

    pub_iso: str | None = None
    if content_obj.get("pubDate"):
        dt = parse_iso_utc(str(content_obj["pubDate"]))
        pub_iso = dt.isoformat(timespec="seconds") if dt else None
    elif content_obj.get("providerPublishTime"):
        try:
            ts = int(content_obj["providerPublishTime"])
            pub_iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")
        except (TypeError, ValueError):
            pub_iso = None

    body = f"{title}\n\n{summary}" if summary else title
    return SourceDocument(
        doc_id=make_doc_id(f"news:{publisher}", title, url),
        title=title,
        content=body,
        source=f"news:{publisher}",
        ticker=ticker.upper().strip(),
        url=url,
        published_at=pub_iso,
    )


def fetch_ticker_news(ticker: str, limit: int = 6) -> list[SourceDocument]:
    """Fetch recent news headlines & summaries for a ticker using resolved symbols."""
    norm = ticker.upper().strip()
    symbol = resolve_symbol(norm) or norm
    try:
        raw_items = yf.Ticker(symbol).news or []
    except Exception as exc:
        logger.debug("News fetch failed for %s (%s): %s", norm, symbol, exc)
        return []

    docs: list[SourceDocument] = []
    for item in raw_items[:limit]:
        if isinstance(item, dict):
            parsed = _parse_yfinance_news_item(norm, item)
            if parsed is not None:
                docs.append(parsed)
    return docs


def fetch_watchlist_news(
    tickers: list[str],
    *,
    per_ticker: int = 4,
    max_workers: int = 6,
) -> list[SourceDocument]:
    """Concurrently fetch recent financial news across the watchlist and deduplicate by doc_id."""
    unique = list(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    if not unique:
        return []

    seen: dict[str, SourceDocument] = {}
    workers = max(1, min(max_workers, len(unique)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(fetch_ticker_news, t, per_ticker): t for t in unique}
        for future in as_completed(future_map):
            try:
                for doc in future.result():
                    seen.setdefault(doc.doc_id, doc)
            except Exception as exc:
                logger.debug("Watchlist news worker failed: %s", exc)
    return list(seen.values())
