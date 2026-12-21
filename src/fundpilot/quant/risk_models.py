"""Institutional financial risk models: GARCH(1,1) + Student-t calibration, Euler risk attribution, & stress testing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fundpilot.quant.metrics import TRADING_DAYS_PER_YEAR


@dataclass
class GarchTParams:
    """Calibrated per-asset GARCH(1,1) parameters + shared Multivariate Student-t structure."""

    tickers: list[str]
    mean_daily: np.ndarray        # (N,) expected daily log return (Bayes-Stein shrunk)
    omega: np.ndarray             # (N,) GARCH intercept
    alpha: np.ndarray             # (N,) shock reactivity
    beta: np.ndarray              # (N,) volatility persistence
    init_var: np.ndarray          # (N,) current EWMA conditional variance
    long_run_var: np.ndarray      # (N,) unconditional sample variance
    corr_matrix: np.ndarray       # (N, N) Ledoit-Wolf style shrunk correlation matrix
    student_df: float             # Estimated Student-t degrees of freedom (nu > 4)
    excess_kurtosis: float        # Average sample excess kurtosis across assets

    def summary_dict(self) -> dict[str, Any]:
        return {
            "student_df": round(float(self.student_df), 2),
            "avg_excess_kurtosis": round(float(self.excess_kurtosis), 2),
            "avg_alpha": round(float(self.alpha.mean()), 4),
            "avg_beta": round(float(self.beta.mean()), 4),
            "persistence": round(float((self.alpha + self.beta).mean()), 4),
            "current_ann_vol_pct": {
                t: round(float(math.sqrt(v * TRADING_DAYS_PER_YEAR) * 100.0), 2)
                for t, v in zip(self.tickers, self.init_var, strict=True)
            },
        }


def shrink_covariance(log_returns: np.ndarray, shrinkage: float = 0.15) -> np.ndarray:
    """Apply diagonal-target Ledoit-Wolf style covariance shrinkage to reduce estimation noise."""
    if log_returns.ndim != 2 or log_returns.shape[0] < 3:
        n = log_returns.shape[1] if log_returns.ndim == 2 else 1
        return np.eye(n, dtype=np.float64) * 1e-4

    sample_cov = np.cov(log_returns, rowvar=False, ddof=1)
    if sample_cov.ndim == 0:
        sample_cov = np.array([[float(sample_cov)]], dtype=np.float64)
    diag_target = np.diag(np.diag(sample_cov))
    lam = min(max(shrinkage, 0.0), 1.0)
    shrunk = (1.0 - lam) * sample_cov + lam * diag_target
    return 0.5 * (shrunk + shrunk.T)


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    return corr


def _ewma_current_variance(returns: np.ndarray, decay: float = 0.94) -> float:
    """Compute RiskMetrics EWMA conditional variance at the latest observation."""
    var = float(np.var(returns, ddof=1)) if len(returns) > 1 else 1e-4
    var = max(var, 1e-8)
    for r in returns:
        var = decay * var + (1.0 - decay) * float(r * r)
    return max(var, 1e-8)


def _estimate_garch_alpha_beta(returns: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """Calibrate stationary GARCH(1,1) (alpha, beta) via variance-targeted QML grid.

    Returns (alpha, beta, h_series, h_next) where:
      - h_series[t] = Var(r_t | F_{t-1}) uses ONLY past shocks up to t-1 (strictly no lookahead)
      - h_next      = Var(r_T | F_{T-1}) is the 1-step-ahead conditional variance after the last obs.
    """
    r = returns - np.mean(returns)
    r2 = r * r
    long_var = max(float(np.mean(r2)), 1e-8)

    # Compact institutional grid satisfying stationarity (alpha + beta < 0.99)
    candidates = [
        (0.05, 0.90),
        (0.07, 0.89),
        (0.09, 0.87),
        (0.12, 0.83),
        (0.15, 0.78),
    ]
    best_ab = (0.08, 0.88)
    best_nll = float("inf")
    best_h = np.full(len(r2), long_var, dtype=np.float64)
    best_h_next = long_var

    for alpha, beta in candidates:
        omega = (1.0 - alpha - beta) * long_var
        h = long_var
        h_series = np.empty(len(r2), dtype=np.float64)
        nll = 0.0
        for idx, val_r2 in enumerate(r2):
            # Strict F_{t-1} conditioning: record h_t and evaluate log-likelihood BEFORE observing r_t^2
            h_series[idx] = h
            nll += math.log(h) + float(val_r2) / h
            h = max(omega + alpha * float(val_r2) + beta * h, 1e-10)
        if nll < best_nll:
            best_nll = nll
            best_ab = (alpha, beta)
            best_h = h_series
            best_h_next = h

    return best_ab[0], best_ab[1], best_h, best_h_next


def _estimate_student_df(std_residuals: np.ndarray) -> tuple[float, float]:
    """Estimate shared Multivariate Student-t degrees of freedom via exact standardized-t MLE.

    Uses properly lagged GARCH standardized residuals z_t = eps_t / sqrt(h_t | F_{t-1}) so
    extreme tail shocks are never squashed by same-day variance lookahead. Maximizes the
    unit-variance Student-t log-likelihood over nu in [4.5, 25.0] (far lower variance than
    4th-moment excess kurtosis).
    """
    all_z: list[np.ndarray] = []
    kurts: list[float] = []
    for col in range(std_residuals.shape[1]):
        x = std_residuals[:, col]
        s = float(np.std(x, ddof=1))
        if s <= 1e-12 or len(x) < 10:
            continue
        z = (x - float(np.mean(x))) / s
        all_z.append(z)
        kurts.append(max(0.0, float(np.mean(z**4)) - 3.0))

    avg_ek = float(np.mean(kurts)) if kurts else 0.0
    if not all_z:
        return 10.0, avg_ek

    z_flat = np.concatenate(all_z)
    z2 = z_flat * z_flat
    n_obs = float(z2.size)

    # Exact unit-variance Student-t(nu) log-likelihood grid search (nu > 4 for finite kurtosis)
    # If X ~ std-t(nu) with Var(X)=1, then X = sqrt((nu-2)/nu) * T_nu, density:
    # f(z; nu) = Gamma((nu+1)/2) / (Gamma(nu/2) * sqrt(pi*(nu-2))) * (1 + z^2 / (nu-2))^(-(nu+1)/2)
    nu_grid = np.linspace(4.5, 25.0, 83)
    best_nu = 25.0
    best_ll = -float("inf")
    for nu in nu_grid:
        nu_f = float(nu)
        const = (
            math.lgamma(0.5 * (nu_f + 1.0))
            - math.lgamma(0.5 * nu_f)
            - 0.5 * math.log(math.pi * (nu_f - 2.0))
        )
        ll = n_obs * const - 0.5 * (nu_f + 1.0) * float(np.sum(np.log1p(z2 / (nu_f - 2.0))))
        if ll > best_ll:
            best_ll = ll
            best_nu = nu_f

    return round(best_nu, 2), avg_ek


def fit_garch_t_params(
    log_returns_df: pd.DataFrame,
    *,
    mean_shrinkage: float = 0.35,
    cov_shrinkage: float = 0.05,
    market_prior_ann: float = 0.07,
) -> GarchTParams:
    """Calibrate Multivariate Student-t + GARCH(1,1) parameters with shrunk mean & covariance.

    Applies Bayes-Stein style shrinkage to sample means toward a conservative market prior
    (7% annualized) so recent momentum outliers do not distort long-horizon risk forecasts.
    """
    tickers = [str(c) for c in log_returns_df.columns]
    arr = log_returns_df.to_numpy(dtype=np.float64)
    n_assets = arr.shape[1]

    sample_mu = arr.mean(axis=0)
    prior_daily = market_prior_ann / TRADING_DAYS_PER_YEAR
    shrunk_mu = (1.0 - mean_shrinkage) * sample_mu + mean_shrinkage * prior_daily

    alphas = np.zeros(n_assets, dtype=np.float64)
    betas = np.zeros(n_assets, dtype=np.float64)
    omegas = np.zeros(n_assets, dtype=np.float64)
    init_vars = np.zeros(n_assets, dtype=np.float64)
    long_vars = np.zeros(n_assets, dtype=np.float64)
    std_resid = np.zeros_like(arr)

    for i in range(n_assets):
        col_ret = arr[:, i]
        lv = max(float(np.var(col_ret, ddof=1)), 1e-8)
        a, b, h_series, h_next = _estimate_garch_alpha_beta(col_ret)
        alphas[i] = a
        betas[i] = b
        omegas[i] = (1.0 - a - b) * lv
        long_vars[i] = lv
        # 1-step-ahead conditional variance Var(r_{T} | F_{T-1})
        init_vars[i] = h_next if len(h_series) > 0 else _ewma_current_variance(col_ret)
        std_resid[:, i] = (col_ret - float(np.mean(col_ret))) / np.sqrt(np.clip(h_series, 1e-10, None))

    # Estimate shrunk correlation matrix on strictly lagged GARCH-standardized residuals (CCC-GARCH)
    cov_shrunk = shrink_covariance(std_resid, shrinkage=cov_shrinkage)
    corr = _cov_to_corr(cov_shrunk)

    df_est, avg_ek = _estimate_student_df(std_resid)
    return GarchTParams(
        tickers=tickers,
        mean_daily=shrunk_mu,
        omega=omegas,
        alpha=alphas,
        beta=betas,
        init_var=init_vars,
        long_run_var=long_vars,
        corr_matrix=corr,
        student_df=df_est,
        excess_kurtosis=avg_ek,
    )


def compute_risk_contributions(
    tickers: list[str],
    weights: Sequence[float] | np.ndarray,
    cov_daily: np.ndarray,
    *,
    tail_asset_returns: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute Euler volatility risk attribution and optional Monte Carlo tail CVaR contribution.

    Euler theorem guarantees sum(component_vol) == portfolio_vol and sum(risk_contrib_pct) == 100%.
    """
    n = len(tickers)
    w = np.asarray(weights, dtype=np.float64).reshape(n)
    w = w / (w.sum() if w.sum() > 0 else 1.0)
    cov_ann = np.asarray(cov_daily, dtype=np.float64).reshape(n, n) * TRADING_DAYS_PER_YEAR

    port_var = max(float(w @ cov_ann @ w), 1e-12)
    port_vol = math.sqrt(port_var)
    mrc = (cov_ann @ w) / port_vol         # Marginal risk contribution
    crc = w * mrc                          # Component risk contribution
    rc_pct = (crc / port_vol) * 100.0

    # Optional empirical Monte Carlo tail CVaR attribution (average weighted asset loss in worst 5% paths)
    tail_cvar_pct: np.ndarray | None = None
    if tail_asset_returns is not None and tail_asset_returns.ndim == 2 and tail_asset_returns.shape[0] > 0:
        # tail_asset_returns: (K_tail, N) cumulative simple returns of each asset in worst 5% portfolio paths
        weighted_tail_loss = -(tail_asset_returns * w[None, :]).mean(axis=0)  # (N,)
        total_tail_loss = float(weighted_tail_loss.sum())
        if abs(total_tail_loss) > 1e-9:
            tail_cvar_pct = (weighted_tail_loss / total_tail_loss) * 100.0

    rows: list[dict[str, Any]] = []
    for i, tk in enumerate(tickers):
        vol_i = math.sqrt(max(float(cov_ann[i, i]), 1e-12)) * 100.0
        w_pct = float(w[i]) * 100.0
        rc = float(rc_pct[i])
        rows.append(
            {
                "ticker": tk,
                "weight_pct": round(w_pct, 2),
                "risk_contrib_pct": round(rc, 2),
                "risk_over_weight_ratio": round(rc / w_pct, 2) if w_pct > 0.01 else 0.0,
                "standalone_vol_pct": round(vol_i, 2),
                "component_vol_pct": round(float(crc[i]) * 100.0, 2),
                "cvar_contrib_pct": round(float(tail_cvar_pct[i]), 2) if tail_cvar_pct is not None else None,
            }
        )

    rows.sort(key=lambda r: r["risk_contrib_pct"], reverse=True)
    return rows


def _asset_stress_bucket(ticker: str) -> str:
    t = ticker.upper()
    if "-USD" in t or "-GBP" in t or "-EUR" in t:
        return "crypto"
    if t in {"EQQQ", "XNAQ", "NVDA", "TSLA", "META", "AMZN", "AAPL", "MSFT", "GOOGL", "^IXIC"}:
        return "us_tech"
    if t.endswith(".L") and t not in {"VUAG.L", "CSP1.L", "SWDA.L", "VWRP.L", "VWRL.L", "EQQQ.L", "XNAQ.L"}:
        return "uk_value"
    if t in {"IEEM"}:
        return "em"
    return "broad_equity"


def run_stress_tests(
    tickers: list[str],
    weights: Sequence[float] | np.ndarray,
    cov_daily: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate portfolio drawdown under 4 institutional financial stress scenarios."""
    n = len(tickers)
    w = np.asarray(weights, dtype=np.float64).reshape(n)
    w = w / (w.sum() if w.sum() > 0 else 1.0)
    daily_vols = np.sqrt(np.clip(np.diag(cov_daily), 1e-10, None))
    ann_vols = daily_vols * math.sqrt(TRADING_DAYS_PER_YEAR)

    # Scenario 1: Liquidity crisis — cross-asset correlation spikes to 0.85 & vol x1.8
    crisis_corr = np.full((n, n), 0.85, dtype=np.float64)
    np.fill_diagonal(crisis_corr, 1.0)
    crisis_cov_ann = np.outer(ann_vols * 1.8, ann_vols * 1.8) * crisis_corr
    crisis_vol = math.sqrt(max(float(w @ crisis_cov_ann @ w), 1e-12))
    # 1-quarter (63d) 99% tail shock under crisis regime
    crisis_qtr_loss = -2.326 * crisis_vol * math.sqrt(63.0 / TRADING_DAYS_PER_YEAR) * 100.0

    # Scenario 2: 2022 Rate-Hike / Tech Drawdown
    shocks_2022 = {
        "us_tech": -0.32,
        "broad_equity": -0.18,
        "em": -0.22,
        "uk_value": -0.06,
        "crypto": -0.60,
    }
    impact_2022 = sum(float(w[i]) * shocks_2022[_asset_stress_bucket(t)] for i, t in enumerate(tickers)) * 100.0

    # Scenario 3: Stagflation & Broad Equity Selloff
    shocks_stag = {
        "us_tech": -0.22,
        "broad_equity": -0.16,
        "em": -0.20,
        "uk_value": -0.10,
        "crypto": -0.40,
    }
    impact_stag = sum(float(w[i]) * shocks_stag[_asset_stress_bucket(t)] for i, t in enumerate(tickers)) * 100.0

    # Scenario 4: Synchronous 5-Sigma One-Day Flash Crash (correlated tail shock)
    impact_flash = -5.0 * float(np.sum(w * daily_vols)) * 100.0

    # Find largest single contributor in 2022 scenario
    contribs_2022 = [
        (t, float(w[i]) * shocks_2022[_asset_stress_bucket(t)] * 100.0)
        for i, t in enumerate(tickers)
    ]
    worst_2022 = min(contribs_2022, key=lambda x: x[1]) if contribs_2022 else ("--", 0.0)

    return [
        {
            "id": "liquidity_corr_spike",
            "name": "流动性危机（相关性飙升至 0.85 + 波动率 1.8x）",
            "name_en": "Liquidity Crisis (Corr → 0.85, Vol ×1.8)",
            "horizon": "1 Quarter (99% Tail)",
            "portfolio_impact_pct": round(crisis_qtr_loss, 2),
            "stressed_ann_vol_pct": round(crisis_vol * 100.0, 2),
            "detail": "模拟 2020.03 式全市场流动性枯竭，资产分散失效、同步下挫。",
        },
        {
            "id": "rate_hike_2022",
            "name": "2022 加息杀估值情景（科技 -32% / 宽基 -18% / Crypto -60%）",
            "name_en": "2022 Rate-Hike Tech Drawdown",
            "horizon": "Cycle Peak-to-Trough",
            "portfolio_impact_pct": round(impact_2022, 2),
            "worst_driver": f"{worst_2022[0]} ({worst_2022[1]:+.2f}%)",
            "detail": "测试高估值成长股与加密资产占比过高时的组合回撤。",
        },
        {
            "id": "stagflation_shock",
            "name": "通胀滞胀冲击（股债双杀 / 全球普跌）",
            "name_en": "Stagflation Macro Shock",
            "horizon": "6 Months",
            "portfolio_impact_pct": round(impact_stag, 2),
            "detail": "模拟高通胀粘性与增长放缓叠加下的跨区域同步回撤。",
        },
        {
            "id": "flash_crash_5sigma",
            "name": "单日 5-Sigma 肥尾闪崩",
            "name_en": "Synchronous 5-Sigma Flash Crash",
            "horizon": "1 Day",
            "portfolio_impact_pct": round(impact_flash, 2),
            "detail": "模拟极端黑天鹅事件触发的单日同步 5 倍标准差冲击。",
        },
    ]
