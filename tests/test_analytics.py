"""Tests for fundpilot.analytics — taxonomy, overlap, compare, and portfolio."""

from __future__ import annotations

from fundpilot.analytics.compare import compare_etfs
from fundpilot.analytics.index_taxonomy import get_index_family, lookup_family_overlap
from fundpilot.analytics.overlap import analyze_watchlist_overlap, compare_overlap
from fundpilot.analytics.portfolio import analyze_portfolio


def test_index_taxonomy_includes_nasdaq_100():
    assert get_index_family("NASDAQ-100") == "us_tech"
    assert lookup_family_overlap("us_large", "us_tech") == 0.50
    assert lookup_family_overlap("us_tech", "us_large") == 0.50


def test_overlap_identical_sp500_etfs():
    res = compare_overlap("VUAG", "CSP1")
    assert res["overlap_pct"] == 0.97
    assert res["overlap_label"] == "极高"


def test_overlap_eqqq_vs_vuag_resolved():
    res = compare_overlap("EQQQ", "VUAG")
    assert res["overlap_pct"] == 0.50
    assert res["overlap_label"] == "中"


def test_watchlist_overlap_report_flags_high_pairs():
    report = analyze_watchlist_overlap(["VUAG", "CSP1", "IEEM"])
    assert len(report["high_overlap_pairs"]) == 1
    pair = report["high_overlap_pairs"][0]
    assert pair["ticker_a"] == "VUAG"
    assert pair["ticker_b"] == "CSP1"
    assert pair["reason"]


def test_compare_etfs_with_price_divergence():
    poll = {
        "data": {
            "VUAG": {"latest_price": 90.0, "daily_change_pct": 1.2},
            "SWDA": {"latest_price": 80.0, "daily_change_pct": 0.4},
        }
    }
    result = compare_etfs("VUAG", "SWDA", poll)
    assert "index_tracked" in result["profile_diff"]
    assert result["price_diff"]["spread_pct"] == 0.8
    assert "spread_note" in result["price_diff"]


def test_portfolio_analysis_concentration_and_em_warning():
    report = analyze_portfolio(["VUAG", "CSP1", "IUSA"])
    assert report["avg_ter"] == 0.07
    assert report["accumulating_count"] == 2
    assert report["distributing_count"] == 1
    assert report["em_exposure_tickers"] == []
    assert any("新兴市场" in w for w in report["concentration_warnings"])
    assert any("地域集中" in w for w in report["concentration_warnings"])
