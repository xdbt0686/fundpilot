"""Live holdings news risk scanner, local PDF/Markdown filing browser, and SEC EDGAR reader."""

from __future__ import annotations

import hashlib
import html
import logging
import re
from pathlib import Path
from typing import Any

import requests

from fundpilot.config import BASE_DIR, DATA_DIR, DOCS_DIR, load_json, save_json, utc_now_iso
from fundpilot.data.price_provider import resolve_symbol

logger = logging.getLogger(__name__)

FILINGS_DIR: Path = DATA_DIR / "filings"
SEC_TICKER_CACHE: Path = BASE_DIR / ".cache" / "sec_company_tickers.json"
SEC_USER_AGENT = "FundPilot-Research/3.0 (personal-portfolio-research@localhost)"

_RISK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("regulatory_legal", re.compile(r"\b(antitrust|lawsuit|sec\s+probe|investigation|regulator|fine|penalty|ban|sanction)\b|反垄断|诉讼|调查|监管|制裁|罚款", re.IGNORECASE)),
    ("earnings_guidance", re.compile(r"\b(guidance\s+cut|profit\s+warning|miss(?:es|ed)?\s+estimates|downgrade|margin\s+pressure|revenue\s+decline)\b|下调指引|业绩不及预期|盈利预警|下调评级|亏损", re.IGNORECASE)),
    ("macro_supply", re.compile(r"\b(tariff|export\s+control|supply\s+chain|shortage|recall|layoff|restructuring)\b|关税|出口管制|供应链|召回|裁员|重组", re.IGNORECASE)),
    ("credit_liquidity", re.compile(r"\b(default|bankruptcy|debt\s+downgrade|liquidity\s+crunch|dilution|going\s+concern)\b|违约|破产|流动性|债务危机|增发稀释", re.IGNORECASE)),
]

_HTML_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+")


def detect_risk_signals(text: str) -> list[str]:
    """Identify potential corporate/market risk catalyst categories in news or filing text."""
    if not text:
        return []
    tags: list[str] = []
    for tag, pat in _RISK_PATTERNS:
        if pat.search(text):
            tags.append(tag)
    return tags


def fetch_live_ticker_news(
    tickers: list[str],
    *,
    per_ticker: int = 5,
) -> list[dict[str, Any]]:
    """Fetch fresh live news per ticker via yfinance and tag potential risk catalysts."""
    import yfinance as yf

    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for raw_ticker in tickers[:12]:
        tk = str(raw_ticker).upper().strip()
        if not tk:
            continue
        symbol = resolve_symbol(tk)
        try:
            raw_news = yf.Ticker(symbol).news or []
        except Exception as exc:
            logger.warning("Failed fetching live news for %s (%s): %s", tk, symbol, exc)
            continue

        count = 0
        for entry in raw_news:
            if count >= per_ticker or not isinstance(entry, dict):
                break
            content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
            title = str(content.get("title") or entry.get("title") or "").strip()
            summary = str(
                content.get("summary")
                or content.get("description")
                or entry.get("summary")
                or ""
            ).strip()
            if not title:
                continue
            key = (tk, title.lower())
            if key in seen:
                continue
            seen.add(key)

            provider_obj = content.get("provider")
            publisher = (
                provider_obj.get("displayName")
                if isinstance(provider_obj, dict)
                else entry.get("publisher")
            ) or "Yahoo Finance"
            canon = content.get("canonicalUrl")
            url = (
                canon.get("url")
                if isinstance(canon, dict)
                else (entry.get("link") or content.get("url") or "")
            )
            pub_date = str(content.get("pubDate") or entry.get("providerPublishTime") or utc_now_iso())

            combined = f"{title}\n{summary}".strip()
            risk_tags = detect_risk_signals(combined)
            doc_id = f"live_news_{hashlib.sha1(f'{tk}:{title}'.encode()).hexdigest()[:12]}"
            items.append(
                {
                    "doc_id": doc_id,
                    "ticker": tk,
                    "symbol": symbol,
                    "title": title,
                    "summary": summary[:800],
                    "source": str(publisher),
                    "url": str(url),
                    "published_at": pub_date,
                    "risk_tags": risk_tags,
                    "has_risk_signal": bool(risk_tags),
                }
            )
            count += 1

    # Prioritize risk-flagged news first so the agent inspects critical signals immediately
    items.sort(key=lambda x: (not x["has_risk_signal"], x["ticker"]))
    return items


# ── Local PDF / Markdown Filing Catalog & Section Browser ─────────────────────


def _extract_pdf_pages(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is required to read PDF filings (pip install pypdf).") from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            txt = (page.extract_text() or "").strip()
        except Exception:
            txt = ""
        pages.append(txt)
    return pages


def _extract_headings(text: str, limit: int = 12) -> list[str]:
    headings: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            h = s.lstrip("#").strip()
            if h:
                headings.append(h[:100])
        elif re.match(r"^(?:ITEM\s+\d+[A-Z]?\.?|PART\s+[IVX]+|Risk\s+Factors|MD&A|Financial\s+Statements)", s, re.IGNORECASE):
            headings.append(s[:100])
        if len(headings) >= limit:
            break
    return headings


def save_uploaded_filing(
    filename: str,
    raw_bytes: bytes,
    *,
    ticker: str | None = None,
    filings_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely save an uploaded PDF/Markdown/TXT financial filing inside data/filings/."""
    target_dir = filings_dir or FILINGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    # Strictly sanitize filename against path traversal
    if ".." in filename:
        raise ValueError("Invalid filename: path traversal is not allowed.")
    base_name = Path(filename).name
    clean_name = _SAFE_FILENAME_RE.sub("_", base_name).strip("._")
    if not clean_name:
        raise ValueError("Filename must not be empty.")
    ext = Path(clean_name).suffix.lower()
    if ext not in {".pdf", ".md", ".txt"}:
        raise ValueError("Only .pdf, .md, and .txt financial documents are supported.")
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise ValueError("File exceeds 25 MB limit.")

    if ticker:
        tk_prefix = re.sub(r"[^A-Z0-9.-]", "", ticker.upper().strip())
        if tk_prefix and not clean_name.upper().startswith(tk_prefix):
            clean_name = f"{tk_prefix}_{clean_name}"

    dest = (target_dir / clean_name).resolve()
    if target_dir.resolve() not in dest.parents:
        raise ValueError("Resolved destination escapes filings directory.")

    dest.write_bytes(raw_bytes)

    if ext == ".pdf":
        pages = _extract_pdf_pages(dest)
        full_text = "\n\n".join(pages)
        page_count = len(pages)
    else:
        full_text = raw_bytes.decode("utf-8", errors="ignore")
        page_count = max(1, (len(full_text) // 2500) + 1)

    return {
        "filename": dest.name,
        "path": str(dest),
        "ticker": ticker.upper().strip() if ticker else None,
        "extension": ext,
        "size_bytes": len(raw_bytes),
        "page_count": page_count,
        "headings": _extract_headings(full_text, limit=10),
        "text": full_text,
    }


def list_local_filings(
    *,
    ticker: str | None = None,
    directories: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """List local PDF / Markdown / TXT financial reports & factsheets with outlines."""
    dirs = directories or [FILINGS_DIR, DOCS_DIR]
    tk_filter = ticker.upper().strip() if ticker else None
    results: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".pdf", ".md", ".txt"}:
                continue
            if p.name in seen_names:
                continue
            if tk_filter and tk_filter not in p.name.upper():
                continue
            seen_names.add(p.name)

            try:
                if p.suffix.lower() == ".pdf":
                    pages = _extract_pdf_pages(p)
                    page_count = len(pages)
                    preview_text = "\n".join(pages[:5])
                else:
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                    page_count = max(1, (len(raw) // 2500) + 1)
                    preview_text = raw[:8000]
                headings = _extract_headings(preview_text, limit=8)
            except Exception as exc:
                logger.warning("Could not inspect filing %s: %s", p.name, exc)
                page_count = 0
                headings = []

            results.append(
                {
                    "source": p.name,
                    "location": "local",
                    "extension": p.suffix.lower(),
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "page_count": page_count,
                    "headings": headings,
                }
            )
    return results


def _extract_section_from_text(
    full_text: str,
    *,
    section_query: str = "",
    max_chars: int = 4_000,
) -> dict[str, Any]:
    """Locate the most relevant section window matching `section_query` inside a long filing."""
    if not full_text:
        return {"excerpt": "", "matched": False, "total_chars": 0}

    q = section_query.strip()
    if not q:
        return {
            "excerpt": full_text[:max_chars],
            "matched": True,
            "match_offset": 0,
            "total_chars": len(full_text),
            "risk_tags": detect_risk_signals(full_text[:max_chars]),
        }

    # Try exact phrase first, then keyword cluster match
    low_text = full_text.lower()
    idx = low_text.find(q.lower())
    matched = idx != -1
    if not matched:
        tokens = [t for t in re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", q.lower()) if len(t) >= 2]
        best_pos = 0
        best_hits = 0
        window = 1500
        step = 500
        for pos in range(0, max(1, len(low_text)), step):
            chunk = low_text[pos : pos + window]
            hits = sum(1 for tok in tokens if tok in chunk)
            if hits > best_hits:
                best_hits = hits
                best_pos = pos
        if best_hits > 0:
            idx = best_pos
            matched = True
        else:
            idx = 0

    start = max(0, idx - 250)
    excerpt = full_text[start : start + max_chars].strip()
    return {
        "excerpt": excerpt,
        "matched": matched,
        "match_offset": start,
        "total_chars": len(full_text),
        "risk_tags": detect_risk_signals(excerpt),
    }


def read_local_filing_section(
    source_name: str,
    *,
    section_query: str = "",
    page_start: int = 1,
    page_end: int = 4,
    max_chars: int = 4_000,
    directories: list[Path] | None = None,
) -> dict[str, Any]:
    """Read specific pages or query-matched sections from a local PDF/Markdown financial report."""
    dirs = directories or [FILINGS_DIR, DOCS_DIR]
    safe_name = Path(source_name).name
    found: Path | None = None
    for d in dirs:
        candidate = d / safe_name
        if candidate.exists() and candidate.is_file():
            found = candidate
            break
    if found is None:
        return {"error": f"Local filing '{safe_name}' not found."}

    if found.suffix.lower() == ".pdf":
        pages = _extract_pdf_pages(found)
        total_pages = len(pages)
        if section_query.strip():
            # Score pages by query relevance and return top window
            full = "\n\n".join(f"[Page {i + 1}]\n{p}" for i, p in enumerate(pages))
            sec = _extract_section_from_text(full, section_query=section_query, max_chars=max_chars)
            return {
                "source": found.name,
                "total_pages": total_pages,
                "section_query": section_query,
                **sec,
            }
        p0 = max(0, page_start - 1)
        p1 = min(total_pages, max(page_start, page_end))
        excerpt = "\n\n".join(f"[Page {i + 1}]\n{pages[i]}" for i in range(p0, p1))[:max_chars]
        return {
            "source": found.name,
            "total_pages": total_pages,
            "pages_read": f"{p0 + 1}-{p1}",
            "excerpt": excerpt,
            "matched": True,
            "risk_tags": detect_risk_signals(excerpt),
        }

    raw = found.read_text(encoding="utf-8", errors="ignore")
    sec = _extract_section_from_text(raw, section_query=section_query, max_chars=max_chars)
    return {
        "source": found.name,
        "total_pages": max(1, (len(raw) // 2500) + 1),
        "section_query": section_query,
        **sec,
    }


# ── Live SEC EDGAR Public Filing Metadata & Section Reader ────────────────────


def _lookup_sec_cik(ticker: str) -> str | None:
    norm = ticker.upper().strip().replace(".", "-")
    cached = load_json(SEC_TICKER_CACHE, None)
    if not isinstance(cached, dict) or not cached:
        try:
            resp = requests.get(
                "https://www.sec.gov/files/company_tickers.json",
                headers={"User-Agent": SEC_USER_AGENT},
                timeout=15,
            )
            resp.raise_for_status()
            raw = resp.json()
            cached = {
                str(v.get("ticker", "")).upper(): str(v.get("cik_str", "")).zfill(10)
                for v in raw.values()
                if isinstance(v, dict) and v.get("ticker")
            }
            save_json(SEC_TICKER_CACHE, cached)
        except Exception as exc:
            logger.warning("SEC CIK ticker lookup failed: %s", exc)
            return None
    return cached.get(norm)


def fetch_sec_edgar_filings(
    ticker: str,
    *,
    form_types: tuple[str, ...] = ("10-K", "10-Q"),
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Fetch recent public SEC EDGAR 10-K/10-Q filing metadata and document URLs for a US ticker."""
    cik = _lookup_sec_cik(ticker)
    if not cik:
        return []
    try:
        resp = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            headers={"User-Agent": SEC_USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("SEC EDGAR submissions fetch failed for %s: %s", ticker, exc)
        return []

    recent = (data.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    acc_nums = recent.get("accessionNumber") or []
    primary_docs = recent.get("primaryDocument") or []
    cik_int = str(int(cik))

    filings: list[dict[str, Any]] = []
    for form, fdate, acc, doc in zip(forms, dates, acc_nums, primary_docs, strict=False):
        if form not in form_types:
            continue
        acc_clean = str(acc).replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc}"
        filings.append(
            {
                "source": url,
                "location": "sec_edgar",
                "ticker": ticker.upper().strip(),
                "company": str(data.get("name") or ticker),
                "form": str(form),
                "filing_date": str(fdate),
                "document": str(doc),
            }
        )
        if len(filings) >= limit:
            break
    return filings


def _clean_html_to_text(raw_html: str) -> str:
    no_script = _HTML_SCRIPT_STYLE_RE.sub(" ", raw_html)
    text = _HTML_TAG_RE.sub("\n", no_script)
    text = html.unescape(text)
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def read_sec_filing_section(
    url: str,
    *,
    section_query: str = "Risk Factors",
    max_chars: int = 4_000,
) -> dict[str, Any]:
    """Download a public SEC EDGAR filing HTML/TXT document and extract the matching section."""
    if not url.startswith("https://www.sec.gov/Archives/edgar/data/"):
        return {"error": "Only official sec.gov/Archives/edgar/data/ URLs are permitted."}
    try:
        resp = requests.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=25)
        resp.raise_for_status()
        # Cap HTML decoding to first 1.5 MB for fast parsing
        cleaned = _clean_html_to_text(resp.text[:1_500_000])
    except Exception as exc:
        return {"error": f"Failed fetching SEC filing: {exc}"}

    sec = _extract_section_from_text(cleaned, section_query=section_query, max_chars=max_chars)
    return {
        "source": url,
        "location": "sec_edgar",
        "section_query": section_query,
        **sec,
    }
