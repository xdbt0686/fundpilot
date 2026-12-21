"""Tests for fundpilot.ml.router and model n-gram feature utilities."""

from __future__ import annotations

from fundpilot.ml.model import build_vocab, encode_ngrams, extract_ngrams
from fundpilot.ml.router import Router, classify_intent, extract_tickers, rule_based_intent


class TestRegexFallback:
    def test_overlap_keyword_zh(self):
        assert rule_based_intent("VUAG和SWDA持仓重叠有多少") == "overlap"

    def test_overlap_keyword_en(self):
        assert rule_based_intent("find duplicate stocks across my ETFs") == "overlap"

    def test_compare_keyword_zh(self):
        assert rule_based_intent("CSP1和VUAG哪个更好") == "compare"

    def test_compare_vs(self):
        assert rule_based_intent("SWDA vs VWRP") == "compare"

    def test_portfolio_keyword_zh(self):
        assert rule_based_intent("我的仓位配置怎么样") == "portfolio"

    def test_portfolio_keyword_en(self):
        assert rule_based_intent("what does my overall allocation look like") == "portfolio"

    def test_ask_fallback(self):
        assert rule_based_intent("今天市场怎么样") == "ask"

    def test_empty_string(self):
        assert rule_based_intent("") == "ask"


class TestTickerExtraction:
    def test_chinese_adjacent_tickers(self):
        found = extract_tickers("VUAG和CSP1重叠严重吗", ["VUAG", "CSP1", "SWDA"])
        assert found == ["VUAG", "CSP1"]

    def test_avoids_substring_inside_english_words(self):
        found = extract_tickers("analyze my portfolio", ["OR", "MY", "VUAG"])
        assert "OR" not in found
        assert "VUAG" not in found

    def test_special_symbol_tickers(self):
        found = extract_tickers("看看 ^GSPC 和 BTC-USD 以及 BP.L", ["^GSPC", "BTC-USD", "BP.L"])
        assert found == ["^GSPC", "BTC-USD", "BP.L"]


class TestClassifyAndRoute:
    def test_classify_intent_pipeline(self):
        intent, tickers = classify_intent("帮我看看有没有买了差不多东西的ETF", ["VUAG", "CSP1"])
        assert intent == "overlap"
        assert tickers == []

    def test_router_populates_overlap_context(self):
        route = Router(["VUAG", "CSP1"]).route("VUAG和CSP1重叠严重吗？")
        assert route["intent"] == "overlap"
        assert "overlap_report" in route["extra_context"]
        assert route["extra_context"]["overlap_report"]["high_overlap_pairs"]

    def test_ngram_vocab_and_encoding(self):
        grams = extract_ngrams("VUAG", sizes=[1, 2])
        assert "v" in grams and "vu" in grams
        vocab = build_vocab(["VUAG overlap", "CSP1 compare"], sizes=[1, 2], max_size=50)
        encoded = encode_ngrams("VUAG", vocab, sizes=[1, 2])
        assert len(encoded) == len(grams)
