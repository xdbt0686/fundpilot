"""Tests for fundpilot.rules.recommendation_rules — technical signal scoring."""

from __future__ import annotations

from fundpilot.rules.recommendation_rules import evaluate_all, evaluate_asset


def _make_item(**kwargs):
    defaults = {
        "latest_price": 100.0,
        "previous_close": 100.0,
        "daily_change_pct": 0.0,
        "week_change_pct": 0.0,
        "month_change_pct": 0.0,
        "vs_ma20_pct": 0.0,
        "volume_ratio": 1.0,
        "asset_type": "uk_asset",
    }
    defaults.update(kwargs)
    return defaults


class TestEvaluateAsset:
    def test_flat_market_hold(self):
        result = evaluate_asset("TEST", _make_item())
        assert result["score"] == 0
        assert result["signal"] == "hold"

    def test_strong_uptrend_strong_buy(self):
        item = _make_item(
            daily_change_pct=3.5,
            week_change_pct=6.0,
            month_change_pct=12.0,
            vs_ma20_pct=8.0,
            volume_ratio=2.5,
        )
        result = evaluate_asset("TEST", item)
        assert result["signal"] == "strong_buy"
        assert result["score"] == 8

    def test_strong_downtrend_strong_sell(self):
        item = _make_item(
            daily_change_pct=-3.5,
            week_change_pct=-6.0,
            month_change_pct=-12.0,
            vs_ma20_pct=-8.0,
            volume_ratio=0.3,
        )
        result = evaluate_asset("TEST", item)
        assert result["signal"] == "strong_sell"
        assert result["score"] == -8

    def test_legacy_weekly_monthly_field_aliases_supported(self):
        item = {
            "latest_price": 100.0,
            "daily_change_pct": 3.5,
            "weekly_change_pct": 6.0,
            "monthly_change_pct": 12.0,
            "vs_ma20_pct": 6.0,
            "volume_ratio": 2.2,
        }
        result = evaluate_asset("TEST", item)
        assert result["signal"] == "strong_buy"
        assert result["price_snapshot"]["week_change_pct"] == 6.0
        assert result["price_snapshot"]["month_change_pct"] == 12.0

    def test_signal_labels_bilingual(self):
        item = _make_item(daily_change_pct=4.0, week_change_pct=8.0, month_change_pct=15.0)
        zh = evaluate_asset("TEST", item, lang="zh")
        en = evaluate_asset("TEST", item, lang="en")
        assert zh["signal_label"] == "强烈买入"
        assert en["signal_label"] == "Strong Buy"

    def test_no_data_item(self):
        result = evaluate_asset("EMPTY", {"latest_price": None}, lang="en")
        assert result["signal"] == "no_data"
        assert result["signal_label"] == "No Data"


class TestEvaluateAll:
    def test_all_tickers_scored_and_ranked(self):
        poll = {
            "data": {
                "VUAG": _make_item(daily_change_pct=3.5, week_change_pct=6.0, month_change_pct=11.0),
                "CSP1": _make_item(daily_change_pct=-3.5, week_change_pct=-6.0, month_change_pct=-11.0),
                "SWDA": _make_item(),
            }
        }
        result = evaluate_all(poll)
        assert set(result["ratings"].keys()) == {"VUAG", "CSP1", "SWDA"}
        assert result["top_picks"][0]["ticker"] == "VUAG"
        assert result["avoid"][0]["ticker"] == "CSP1"

    def test_empty_poll(self):
        assert evaluate_all({})["ratings"] == {}
