"""Autonomous financial research tools: live holdings news risk scan & SEC/PDF filing browser."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from fundpilot.agent.tools.registry import ToolContext, ToolPermission, ToolSpec
from fundpilot.data.filings import (
    fetch_live_ticker_news,
    fetch_sec_edgar_filings,
    list_local_filings,
    read_local_filing_section,
    read_sec_filing_section,
)


class FetchLiveNewsArgs(BaseModel):
    tickers: list[str] | None = Field(
        default=None,
        description=(
            "Target tickers to scan for live breaking news and risk catalysts. "
            "Defaults to synced Trading 212 holdings or active watchlist."
        ),
    )
    per_ticker: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Max recent news articles to retrieve per ticker.",
    )
    ingest_to_rag: bool = Field(
        default=True,
        description="Also index fetched live news into Hybrid RAG for numbered citation grounding.",
    )


class ListFilingsArgs(BaseModel):
    ticker: str | None = Field(
        default=None,
        description="Optional ticker symbol (e.g. 'NVDA', 'AAPL', 'VUAG') to filter local PDFs and query SEC EDGAR 10-K/10-Q filings.",
    )
    include_sec_edgar: bool = Field(
        default=True,
        description="When a US ticker is given, also query official SEC EDGAR for recent 10-K and 10-Q filings.",
    )


class ReadFilingSectionArgs(BaseModel):
    source: str = Field(
        ...,
        min_length=2,
        description="Filing filename from `list_filings` (e.g. 'NVDA_10K.pdf') OR an official sec.gov Archives URL.",
    )
    section_query: str = Field(
        default="",
        description=(
            "Section or topic to jump to (e.g. 'Item 1A Risk Factors', 'MD&A', 'Cash Flows', "
            "'TER', 'Top Holdings'). Leave empty to read pages sequentially."
        ),
    )
    page_start: int = Field(default=1, ge=1, le=500)
    page_end: int = Field(default=3, ge=1, le=500)


def _handle_fetch_live_news(args: FetchLiveNewsArgs, ctx: ToolContext) -> dict[str, Any]:
    if args.tickers:
        tickers = [t.upper().strip() for t in args.tickers if t.strip()][:10]
    elif ctx.broker_holdings:
        tickers = [str(p["ticker"]).upper() for p in ctx.broker_holdings if p.get("ticker")][:10]
    else:
        tickers = [t.upper().strip() for t in ctx.watchlist[:6] if t.strip()]

    articles = fetch_live_ticker_news(tickers, per_ticker=args.per_ticker)

    indexed = 0
    if args.ingest_to_rag and articles:
        try:
            from fundpilot.rag.chunker import SourceDocument
            from fundpilot.rag.retriever import get_retriever

            docs = [
                SourceDocument(
                    doc_id=a["doc_id"],
                    title=a["title"],
                    content=f"{a['title']}\n\n{a['summary']}".strip(),
                    ticker=a["ticker"],
                    source=a["source"],
                    url=a["url"],
                    published_at=a["published_at"],
                )
                for a in articles
            ]
            indexed = get_retriever().add_documents(docs) if hasattr(get_retriever(), "add_documents") else 0
        except Exception:
            indexed = 0

    risk_flagged = [a for a in articles if a.get("has_risk_signal")]
    return {
        "tickers_scanned": tickers,
        "total_articles": len(articles),
        "risk_flagged_count": len(risk_flagged),
        "indexed_chunks": indexed,
        "hits": [
            {
                "citation": f"[{i + 1}]",
                "ticker": a["ticker"],
                "title": a["title"],
                "source": a["source"],
                "published_at": a["published_at"],
                "url": a["url"],
                "risk_tags": a["risk_tags"],
                "text": a["summary"] or a["title"],
            }
            for i, a in enumerate(articles[:12])
        ],
    }


def _handle_list_filings(args: ListFilingsArgs, _ctx: ToolContext) -> dict[str, Any]:
    local = list_local_filings(ticker=args.ticker)
    sec: list[dict[str, Any]] = []
    if args.include_sec_edgar and args.ticker:
        sec = fetch_sec_edgar_filings(args.ticker, limit=3)
    return {
        "ticker": args.ticker.upper().strip() if args.ticker else None,
        "local_filings": local,
        "sec_edgar_filings": sec,
        "total": len(local) + len(sec),
    }


def _handle_read_filing_section(args: ReadFilingSectionArgs, _ctx: ToolContext) -> dict[str, Any]:
    src = args.source.strip()
    if src.startswith("https://"):
        res = read_sec_filing_section(src, section_query=args.section_query or "Risk Factors")
    else:
        res = read_local_filing_section(
            src,
            section_query=args.section_query,
            page_start=args.page_start,
            page_end=args.page_end,
        )

    if res.get("error"):
        return res
    return {
        "source": res.get("source"),
        "section_query": res.get("section_query", ""),
        "total_pages": res.get("total_pages"),
        "pages_read": res.get("pages_read"),
        "matched": res.get("matched", True),
        "risk_tags": res.get("risk_tags", []),
        "hits": [
            {
                "citation": "[1]",
                "title": f"{res.get('source')} ({args.section_query or res.get('pages_read') or 'excerpt'})",
                "source": res.get("location", "filing"),
                "text": res.get("excerpt", ""),
            }
        ],
    }


def get_research_tool_specs() -> list[ToolSpec]:
    """Return autonomous news risk scanning and financial filing browsing tool specifications."""
    return [
        ToolSpec(
            name="fetch_live_news",
            description=(
                "Fetch fresh real-time news for holdings or target tickers and flag potential corporate/macro "
                "risk catalysts (regulatory probes, lawsuits, guidance cuts, tariffs, credit stress)."
            ),
            args_schema=FetchLiveNewsArgs,
            handler=_handle_fetch_live_news,
            permission=ToolPermission.READ_ONLY,
            timeout_seconds=35.0,
            sanitize_external_text=True,
        ),
        ToolSpec(
            name="list_filings",
            description=(
                "List available local uploaded financial report PDFs/ETF Factsheets (with page counts & headings) "
                "and query official SEC EDGAR for recent 10-K / 10-Q filings for US tickers."
            ),
            args_schema=ListFilingsArgs,
            handler=_handle_list_filings,
            permission=ToolPermission.READ_ONLY,
            timeout_seconds=25.0,
        ),
        ToolSpec(
            name="read_filing_section",
            description=(
                "Browse and read specific sections (e.g. 'Item 1A Risk Factors', 'MD&A', 'Cash Flows', 'TER') "
                "or page ranges of a local PDF/Markdown filing or an official SEC EDGAR 10-K/10-Q filing URL."
            ),
            args_schema=ReadFilingSectionArgs,
            handler=_handle_read_filing_section,
            permission=ToolPermission.READ_ONLY,
            timeout_seconds=35.0,
            sanitize_external_text=True,
        ),
    ]
