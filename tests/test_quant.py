"""Tests for M3 quant risk metrics, CPU/CUDA Monte Carlo parity, v3 semantic router, and API."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fundpilot.api.server import create_app
from fundpilot.db.session import DatabaseManager
from fundpilot.ml.semantic_classifier import SemanticIntentClassifier
from fundpilot.quant.metrics import (
    compute_asset_risk_metrics,
    compute_correlation_matrix,
    compute_log_returns,
)
from fundpilot.quant.monte_carlo import (
    simulate_efficient_frontier,
    simulate_garch_t_mc,
    simulate_portfolio_mc,
)
from fundpilot.quant.risk_models import (
    compute_risk_contributions,
    fit_garch_t_params,
    run_stress_tests,
)
from fundpilot.rag.embedder import HashingDenseEmbedder


def _synthetic_prices(n_days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    factor = rng.normal(0.0005, 0.01, size=n_days)
    r_a = factor + rng.normal(0.0, 0.003, size=n_days)
    r_b = 0.9 * factor + rng.normal(0.0, 0.004, size=n_days)
    r_c = -0.6 * factor + rng.normal(0.0002, 0.008, size=n_days)
    return pd.DataFrame(
        {
            "VUAG": 100.0 * np.exp(np.cumsum(r_a)),
            "CSP1": 100.0 * np.exp(np.cumsum(r_b)),
            "TLT": 100.0 * np.exp(np.cumsum(r_c)),
        },
        index=dates,
    )


def test_asset_risk_metrics_and_correlation_matrix():
    df = _synthetic_prices(120)
    metrics = compute_asset_risk_metrics(df)
    assert set(metrics.keys()) == {"VUAG", "CSP1", "TLT"}
    for item in metrics.values():
        assert item["max_drawdown_pct"] <= 0.0
        assert item["annual_volatility_pct"] > 0.0
        assert 0.0 <= item["rsi_14"] <= 100.0
        assert item["macd"]["macd"] is not None

    corr = compute_correlation_matrix(df)
    assert corr["tickers"] == ["VUAG", "CSP1", "TLT"]
    # VUAG and CSP1 share positive factor; TLT is negatively correlated
    assert corr["matrix"][0][1] > 0.6
    assert corr["matrix"][0][2] < -0.2


def test_monte_carlo_numpy_and_torch_statistical_parity():
    df = _synthetic_prices(160)
    log_ret = compute_log_returns(df)
    tickers = list(log_ret.columns)
    mu = log_ret.mean().to_numpy()
    cov = log_ret.cov().to_numpy()

    res_np = simulate_portfolio_mc(
        tickers, mu, cov, n_paths=20_000, horizon_days=126, backend="numpy", seed=42
    )
    res_torch = simulate_portfolio_mc(
        tickers, mu, cov, n_paths=20_000, horizon_days=126, backend="auto", seed=99
    )

    assert res_np.n_paths == 20_000
    assert res_np.cvar_95_pct >= res_np.var_95_pct
    assert res_np.var_99_pct >= res_np.var_95_pct
    assert res_np.p95_max_drawdown_pct <= res_np.mean_max_drawdown_pct <= 0.0

    # Distributions from independent Monte Carlo draws must match within ~1.5 percentage points
    assert abs(res_np.expected_return_pct - res_torch.expected_return_pct) < 1.5
    assert abs(res_np.var_95_pct - res_torch.var_95_pct) < 1.5


def test_efficient_frontier_returns_normalized_weights():
    df = _synthetic_prices(120)
    log_ret = compute_log_returns(df)
    ef = simulate_efficient_frontier(
        list(log_ret.columns),
        log_ret.mean().to_numpy(),
        log_ret.cov().to_numpy(),
        n_portfolios=5_000,
        backend="auto",
    )
    w_sharpe = ef["max_sharpe"]["weights"]
    w_minvol = ef["min_volatility"]["weights"]
    assert abs(sum(w_sharpe.values()) - 1.0) < 1e-2
    assert abs(sum(w_minvol.values()) - 1.0) < 1e-2
    assert ef["min_volatility"]["annual_volatility_pct"] <= ef["max_sharpe"]["annual_volatility_pct"] + 1e-2


def test_v3_semantic_intent_classifier_trains_and_predicts():
    texts = [
        "VUAG和CSP1持仓重叠高吗？",
        "check overlap between ETFs",
        "对比VUAG和SWDA哪个更好",
        "compare SWDA vs VWRP fees",
        "分析我的整体ETF组合配置",
        "overall portfolio allocation review",
        "今天NVDA涨了多少？",
        "what is the latest market price?",
    ] * 4
    labels = ["overlap", "overlap", "compare", "compare", "portfolio", "portfolio", "ask", "ask"] * 4

    clf = SemanticIntentClassifier(embedder=HashingDenseEmbedder(dim=128))
    info = clf.fit(texts, labels, epochs=25, batch_size=8)
    assert info["train_samples"] == len(texts)

    pred = clf.predict("VUAG和CSP1持仓重叠吗？")
    assert pred["intent"] == "overlap"
    assert 0.0 <= pred["confidence"] <= 1.0


def test_quant_api_endpoints():
    app = create_app(db_manager=DatabaseManager("sqlite+aiosqlite:///:memory:"))
    df = _synthetic_prices(100)

    with (
        patch("fundpilot.api.server.fetch_close_matrix", return_value=df),
        TestClient(app) as client,
    ):
        corr_resp = client.get("/api/quant/correlation", params={"tickers": "VUAG,CSP1,TLT", "period": "6mo"})
        assert corr_resp.status_code == 200
        assert corr_resp.json()["tickers"] == ["VUAG", "CSP1", "TLT"]

        risk_resp = client.post(
            "/api/quant/risk",
            json={
                "tickers": ["VUAG", "CSP1", "TLT"],
                "period": "1y",
                "n_paths": 5_000,
                "horizon_days": 63,
                "backend": "numpy",
                "model": "garch_t",
            },
        )
        assert risk_resp.status_code == 200
        body = risk_resp.json()
        assert body["monte_carlo"]["backend_used"] == "numpy"
        assert body["monte_carlo"]["model_type"] == "garch_t"
        assert body["monte_carlo"]["n_paths"] == 5_000
        assert body["garch_calibration"] is not None
        assert body["normal_baseline"] is not None
        assert len(body["risk_contributions"]) == 3
        assert abs(sum(r["risk_contrib_pct"] for r in body["risk_contributions"]) - 100.0) < 0.2
        assert len(body["stress_tests"]) == 4
        assert "max_sharpe" in body["efficient_frontier"]
        assert len(body["correlation"]["matrix"]) == 3


def test_garch_t_calibration_and_simulation_parity():
    df = _synthetic_prices(180)
    log_ret = compute_log_returns(df)
    params = fit_garch_t_params(log_ret)

    assert len(params.tickers) == 3
    assert np.all(params.alpha + params.beta < 1.0)
    assert np.all(params.omega > 0.0)
    assert 4.5 <= params.student_df <= 25.0

    res_np = simulate_garch_t_mc(params, n_paths=15_000, horizon_days=126, backend="numpy", seed=42)
    res_auto = simulate_garch_t_mc(params, n_paths=15_000, horizon_days=126, backend="auto", seed=99)

    assert res_np.model_type == "garch_t"
    assert res_np.cvar_95_pct >= res_np.var_95_pct
    assert res_np.var_99_pct >= res_np.var_95_pct
    assert res_np.tail_asset_returns is not None
    assert res_np.tail_asset_returns.shape[1] == 3
    assert abs(res_np.var_95_pct - res_auto.var_95_pct) < 2.0
    assert abs(res_np.cvar_95_pct - res_auto.cvar_95_pct) < 2.5

    # Heavier tail (smaller df) must produce higher extreme tail CVaR than near-Gaussian df=25
    heavy_params = fit_garch_t_params(log_ret)
    heavy_params.student_df = 4.6
    light_params = fit_garch_t_params(log_ret)
    light_params.student_df = 25.0
    res_heavy = simulate_garch_t_mc(heavy_params, n_paths=20_000, horizon_days=126, backend="numpy", seed=7)
    res_light = simulate_garch_t_mc(light_params, n_paths=20_000, horizon_days=126, backend="numpy", seed=7)
    assert res_heavy.cvar_95_pct > res_light.cvar_95_pct


def test_euler_risk_contributions_and_stress_tests():
    df = _synthetic_prices(140)
    log_ret = compute_log_returns(df)
    tickers = list(log_ret.columns)
    weights = [0.5, 0.3, 0.2]
    cov = log_ret.cov().to_numpy()

    params = fit_garch_t_params(log_ret)
    mc = simulate_garch_t_mc(params, weights=weights, n_paths=4_000, horizon_days=63, backend="numpy", seed=11)
    rc = compute_risk_contributions(tickers, weights, cov, tail_asset_returns=mc.tail_asset_returns)

    assert len(rc) == 3
    assert abs(sum(r["risk_contrib_pct"] for r in rc) - 100.0) < 0.15
    assert all(r["cvar_contrib_pct"] is not None for r in rc)

    stress = run_stress_tests(tickers, weights, cov)
    assert len(stress) == 4
    assert all(s["portfolio_impact_pct"] < 0.0 for s in stress)


def test_garch_t_parameter_recovery_without_lookahead_bias():
    """Verify strictly lagged F_{t-1} GARCH(1,1) + Student-t MLE recovers true nu=6.0 (never squashed to 25)."""
    rng = np.random.default_rng(42)
    n_days, n_assets, true_df = 1_800, 3, 6.0
    omega, alpha, beta = 0.05 * 1e-4, 0.09, 0.86
    returns = np.zeros((n_days, n_assets), dtype=np.float64)
    h = np.full(n_assets, 1e-4, dtype=np.float64)
    for t in range(n_days):
        u = rng.chisquare(true_df)
        eps = rng.standard_normal(n_assets) * np.sqrt((true_df - 2.0) / u)
        shock = np.sqrt(h) * eps
        returns[t] = shock
        h = omega + alpha * (shock * shock) + beta * h

    df_syn = pd.DataFrame(returns, columns=["A", "B", "C"])
    params = fit_garch_t_params(df_syn)
    assert 4.5 <= params.student_df <= 8.5
    assert 0.06 <= float(params.alpha.mean()) <= 0.13
    assert 0.80 <= float(params.beta.mean()) <= 0.92


def test_strict_financebench_scorer_blocks_year_and_unit_false_positives():
    from evals.public_benchmark import score_financebench_answer

    # Calendar year 2018 MUST NOT match monetary target $2,018 million
    ok_year, _ = score_financebench_answer(
        "In FY2018, revenue was $2,117 million.",
        "$2,018 million",
        question="What was FY2018 revenue?",
    )
    assert ok_year is False

    # Valid billion-to-million unit conversion MUST pass
    ok_unit, _ = score_financebench_answer(
        "In FY2018, revenue was $2.018 billion.",
        "$2,018 million",
        question="What was FY2018 revenue?",
    )
    assert ok_unit is True

    # Wrong unit ($2.018M vs $2,018M) MUST fail
    ok_wrong_unit, _ = score_financebench_answer(
        "Revenue was $2.018 million.",
        "$2,018 million",
        question="What was FY2018 revenue?",
    )
    assert ok_wrong_unit is False

    # Opposite direction polarity MUST fail
    ok_dir, _ = score_financebench_answer(
        "Operating margin decreased by -5.3%.",
        "Operating margin increased by 5.3%",
        question="How did margin change?",
    )
    assert ok_dir is False
