"""Tests for Trading 212 read-only client, ticker mapping, XNAQ integration, and real-weight risk."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fundpilot.api.server import create_app
from fundpilot.data.price_provider import resolve_symbol
from fundpilot.data.static_provider import clear_profile_cache, get_etf_profile
from fundpilot.data.trading212 import Trading212Client, map_t212_ticker
from fundpilot.db.session import DatabaseManager


def test_xnaq_profile_and_symbol_override():
    clear_profile_cache()
    profile = get_etf_profile("XNAQ")
    assert profile is not None
    assert profile["isin"] == "IE00BMFKG444"
    assert profile["ter"] == 0.20
    assert profile["index_tracked"] == "NASDAQ-100"
    assert resolve_symbol("XNAQ") == "XNAQ.L"


def test_map_t212_ticker_covers_lse_us_and_eu():
    assert map_t212_ticker("XNAQl_EQ") == "XNAQ"
    assert map_t212_ticker("VUAGl_EQ") == "VUAG"
    assert map_t212_ticker("HMWOl_EQ") == "HMWS"
    assert map_t212_ticker("BPl_EQ") == "BP.L"
    assert map_t212_ticker("AAPL_US_EQ") == "AAPL"
    assert map_t212_ticker("VWCEd_EQ") == "VWCE.DE"


def test_trading212_client_is_strictly_read_only_and_computes_weights():
    client = Trading212Client(api_key="test_key", api_secret="test_secret", env="demo")
    assert client.is_configured is True
    assert not hasattr(client, "place_order")
    assert not hasattr(client, "post")

    def fake_get(endpoint: str):
        if "instruments" in endpoint:
            return [
                {"ticker": "XNAQl_EQ", "shortName": "XNAQ", "name": "Xtrackers NASDAQ 100", "isin": "IE00BMFKG444", "currencyCode": "GBP"},
                {"ticker": "VUAGl_EQ", "shortName": "VUAG", "name": "Vanguard S&P 500", "isin": "IE00BFMXXD54", "currencyCode": "GBP"},
            ]
        if "cash" in endpoint:
            return {"free": 500.0, "invested": 1500.0, "total": 2150.0, "ppl": 150.0, "result": 20.0}
        if "portfolio" in endpoint:
            return [
                {"ticker": "XNAQl_EQ", "quantity": 10.0, "averagePrice": 40.0, "currentPrice": 50.0, "ppl": 100.0, "fxPpl": 0.0},
                {"ticker": "VUAGl_EQ", "quantity": 20.0, "averagePrice": 70.0, "currentPrice": 75.0, "ppl": 100.0, "fxPpl": 0.0},
            ]
        return {}

    with (
        patch.object(client, "_get", side_effect=fake_get),
        patch("fundpilot.data.trading212.load_json", return_value={}),
        patch("fundpilot.data.trading212.save_json"),
    ):
        snap = client.sync_snapshot()

    assert snap["env"] == "demo"
    assert snap["account"]["total"] == 2150.0
    assert len(snap["positions"]) == 2
    # VUAG: 20*75=1500 (75%), XNAQ: 10*50=500 (25%)
    assert snap["positions"][0]["ticker"] == "VUAG"
    assert snap["positions"][0]["weight"] == 0.75
    assert snap["positions"][1]["ticker"] == "XNAQ"
    assert snap["positions"][1]["weight"] == 0.25


def test_t212_sync_api_and_real_weight_cuda_risk():
    app = create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))

    fake_sync = {
        "broker": "trading212",
        "env": "demo",
        "synced_at": "2026-06-01T12:00:00+00:00",
        "account": {"env": "demo", "currency": "GBP", "free": 200.0, "invested": 1800.0, "total": 2050.0, "ppl": 50.0, "result": 10.0},
        "positions": [
            {"ticker": "VUAG", "t212_ticker": "VUAGl_EQ", "name": "Vanguard S&P 500", "isin": "IE00BFMXXD54", "quantity": 15.0, "avg_price": 80.0, "current_price": 80.0, "market_value": 1200.0, "ppl": 30.0, "fx_ppl": 0.0, "pnl_pct": 2.5, "weight": 0.6, "currency": "GBP"},
            {"ticker": "XNAQ", "t212_ticker": "XNAQl_EQ", "name": "Xtrackers NASDAQ 100", "isin": "IE00BMFKG444", "quantity": 20.0, "avg_price": 40.0, "current_price": 40.0, "market_value": 800.0, "ppl": 20.0, "fx_ppl": 0.0, "pnl_pct": 2.5, "weight": 0.4, "currency": "GBP"},
        ],
    }

    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-01-01", periods=90, freq="B")
    prices_df = pd.DataFrame(
        {
            "VUAG": 80.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 90))),
            "XNAQ": 40.0 * np.exp(np.cumsum(rng.normal(0.0007, 0.014, 90))),
        },
        index=dates,
    )

    mock_client = MagicMock()
    mock_client.is_configured = True
    mock_client.sync_snapshot.return_value = fake_sync

    with (
        patch("fundpilot.api.server.Trading212Client", return_value=mock_client),
        patch("fundpilot.api.server.add_tickers_to_watchlist"),
        patch("fundpilot.api.server.fetch_close_matrix", return_value=prices_df),
        TestClient(app) as client,
    ):
        sync_resp = client.post("/api/broker/t212/sync", json={"sync_watchlist": True, "pin_to_focus": True})
        assert sync_resp.status_code == 200
        assert sync_resp.json()["saved_positions"] == 2

        # Syncing with pin_to_focus=True automatically stars VUAG & XNAQ
        focus = client.get("/api/focus").json()["tickers"]
        assert "VUAG" in focus and "XNAQ" in focus

        # Real-weight Monte Carlo simulation uses synced T212 weights (60% VUAG / 40% XNAQ)
        risk_resp = client.post(
            "/api/quant/risk",
            json={"use_broker_weights": True, "n_paths": 5_000, "horizon_days": 63, "backend": "numpy"},
        )
        assert risk_resp.status_code == 200
        body = risk_resp.json()
        assert body["weight_source"] == "trading212"
        assert body["current_weights"]["VUAG"] == 0.6
        assert body["current_weights"]["XNAQ"] == 0.4
        assert "rebalance_delta_to_max_sharpe" in body


def test_save_t212_config_persists_without_echoing_secrets(tmp_path):
    from fundpilot.config import save_t212_config

    env_file = tmp_path / ".env"
    env_file.write_text("OLLAMA_MODEL=qwen2.5:7b\n", encoding="utf-8")

    res = save_t212_config(env="live", api_key="k123", api_secret="s456", env_path=env_file)
    assert res == {"configured": True, "has_secret": True, "env": "live"}
    assert "k123" not in str(res)
    assert "s456" not in str(res)

    text = env_file.read_text(encoding="utf-8")
    assert "OLLAMA_MODEL=qwen2.5:7b" in text
    assert "TRADING212_ENV=live" in text
    assert "TRADING212_API_KEY=k123" in text
    assert "TRADING212_API_SECRET=s456" in text
