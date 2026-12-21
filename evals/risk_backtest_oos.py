"""Institutional Out-of-Sample Rolling VaR Backtest: Normal GBM vs GARCH(1,1) + Student-t.

Evaluates 1-day-ahead out-of-sample portfolio VaR(95%) and VaR(99%) forecasts over real
multi-year historical market data using a strict walk-forward rolling calibration window
(zero lookahead bias):
  1. Empirical Breach Rate (target: 5.00% for VaR95, 1.00% for VaR99)
  2. Kupiec Proportion of Failures (POF) Likelihood Ratio Test (LR_uc, p-value)
  3. Christoffersen Conditional Coverage Test (LR_cc = LR_uc + LR_ind, p-value) —
     specifically tests whether breaches cluster during volatility spikes!
  4. Asymmetric Quantile (Pinball) Loss (lower is better; strictly proper scoring rule for VaR)
  5. Basel III Traffic Light Zone (Green / Yellow / Red for 99% VaR scaled to 250 days)

Run:
    python evals/risk_backtest_oos.py --append-report
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fundpilot.quant.metrics import compute_log_returns, fetch_close_matrix
from fundpilot.quant.risk_models import fit_garch_t_params


def kupiec_pof_test(breaches: np.ndarray, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) Unconditional Coverage Likelihood Ratio test (chi2 df=1)."""
    n = len(breaches)
    x = int(np.sum(breaches))
    if n == 0:
        return 0.0, 1.0
    p_hat = min(max(x / n, 1e-12), 1.0 - 1e-12)
    ll_null = (n - x) * math.log(1.0 - alpha) + x * math.log(alpha)
    ll_alt = (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)
    lr_uc = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(1.0 - chi2.cdf(lr_uc, df=1))
    return round(lr_uc, 4), round(p_val, 4)


def christoffersen_cc_test(breaches: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Christoffersen (1998) Independence (df=1) & Conditional Coverage (df=2) tests."""
    b = breaches.astype(int)
    lr_uc, _ = kupiec_pof_test(b, alpha)
    if len(b) < 2:
        return 0.0, lr_uc, 1.0

    n00 = int(np.sum((b[:-1] == 0) & (b[1:] == 0)))
    n01 = int(np.sum((b[:-1] == 0) & (b[1:] == 1)))
    n10 = int(np.sum((b[:-1] == 1) & (b[1:] == 0)))
    n11 = int(np.sum((b[:-1] == 1) & (b[1:] == 1)))

    def _safe_ll(k: int, total: int, p: float) -> float:
        if total == 0:
            return 0.0
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        return (total - k) * math.log(1.0 - p) + k * math.log(p)

    n_tot = n00 + n01 + n10 + n11
    pi = (n01 + n11) / max(n_tot, 1)
    pi0 = n01 / max(n00 + n01, 1) if (n00 + n01) > 0 else pi
    pi1 = n11 / max(n10 + n11, 1) if (n10 + n11) > 0 else pi

    ll_ind_null = _safe_ll(n01 + n11, n_tot, pi)
    ll_ind_alt = _safe_ll(n01, n00 + n01, pi0) + _safe_ll(n11, n10 + n11, pi1)
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    lr_cc = lr_uc + lr_ind
    p_cc = float(1.0 - chi2.cdf(lr_cc, df=2))
    return round(lr_ind, 4), round(lr_cc, 4), round(p_cc, 4)


def quantile_pinball_loss(realized_returns: np.ndarray, var_thresholds: np.ndarray, alpha: float) -> float:
    """Strictly proper asymmetric quantile (pinball) loss for VaR at lower tail probability alpha.

    Here `var_thresholds` are negative return cutoffs (e.g. -0.025 for a 2.5% VaR loss).
    """
    diff = realized_returns - var_thresholds
    loss = np.where(diff < 0.0, (alpha - 1.0) * diff, alpha * diff)
    return float(np.mean(loss) * 10_000.0)  # in basis points (bps)


def run_oos_var_backtest(
    tickers: list[str] | None = None,
    *,
    period: str = "5y",
    window: int = 250,
    recal_every: int = 21,
) -> dict[str, Any]:
    """Run strict walk-forward 1-day-ahead out-of-sample VaR(95%) & VaR(99%) backtest."""
    chosen = tickers or ["SPY", "QQQ", "IWM", "TLT", "GLD"]
    prices_df = fetch_close_matrix(chosen, period=period)
    if prices_df.empty or len(prices_df) <= window + 50:
        raise RuntimeError(f"Insufficient real market data fetched for {chosen} (rows={len(prices_df)})")

    log_ret_df = compute_log_returns(prices_df)
    cols = list(log_ret_df.columns)
    n_assets = len(cols)
    weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    arr = log_ret_df.to_numpy(dtype=np.float64)
    dates = log_ret_df.index

    # Out-of-sample arrays
    oos_dates: list[str] = []
    realized_port_ret: list[float] = []

    gbm_var95: list[float] = []
    gbm_var99: list[float] = []
    gt_var95: list[float] = []
    gt_var99: list[float] = []

    # Dynamic GARCH(1,1) state carried forward strictly without lookahead
    garch_params = None
    h_curr: np.ndarray | None = None
    z95_norm = float(norm.ppf(0.05))
    z99_norm = float(norm.ppf(0.01))

    for t in range(window, len(arr)):
        train_df = log_ret_df.iloc[t - window : t]
        train_arr = arr[t - window : t]

        # ── Model 1: Constant-Volatility Normal GBM (rolling sample mean & cov) ──
        mu_gbm = train_arr.mean(axis=0)
        cov_gbm = np.cov(train_arr, rowvar=False, ddof=1)
        port_mu_gbm = float(weights @ mu_gbm)
        port_sigma_gbm = math.sqrt(max(float(weights @ cov_gbm @ weights), 1e-12))

        q95_gbm = port_mu_gbm + z95_norm * port_sigma_gbm
        q99_gbm = port_mu_gbm + z99_norm * port_sigma_gbm

        # ── Model 2: Calibrated GARCH(1,1) + Multivariate Student-t ──────────────
        if garch_params is None or (t - window) % recal_every == 0:
            garch_params = fit_garch_t_params(train_df)
            h_curr = garch_params.init_var.copy()
        else:
            # 1-step-ahead GARCH(1,1) variance update using yesterday's realized shock (t-1)
            prev_eps = arr[t - 1] - garch_params.mean_daily
            h_curr = np.maximum(
                garch_params.omega + garch_params.alpha * (prev_eps**2) + garch_params.beta * h_curr,
                1e-10,
            )

        # Conditional covariance matrix Sigma_t = D_t R D_t, where D_t = diag(sqrt(h_t))
        std_t = np.sqrt(h_curr)
        cov_t = np.outer(std_t, std_t) * garch_params.corr_matrix
        port_mu_gt = float(weights @ garch_params.mean_daily)
        port_sigma_gt = math.sqrt(max(float(weights @ cov_t @ weights), 1e-12))

        # Exact unit-variance standardized Student-t quantile: scale = sqrt((nu - 2) / nu)
        nu = garch_params.student_df
        t_scale = math.sqrt((nu - 2.0) / nu)
        q95_gt = port_mu_gt + float(student_t.ppf(0.05, df=nu)) * t_scale * port_sigma_gt
        q99_gt = port_mu_gt + float(student_t.ppf(0.01, df=nu)) * t_scale * port_sigma_gt

        # Realized out-of-sample portfolio return on day t (strictly unseen during forecast!)
        r_real = float(weights @ (np.exp(arr[t]) - 1.0))

        oos_dates.append(str(dates[t].date()))
        realized_port_ret.append(r_real)
        gbm_var95.append(q95_gbm)
        gbm_var99.append(q99_gbm)
        gt_var95.append(q95_gt)
        gt_var99.append(q99_gt)

    r_arr = np.asarray(realized_port_ret, dtype=np.float64)

    def _eval_model(v95: list[float], v99: list[float]) -> dict[str, Any]:
        a95 = np.asarray(v95, dtype=np.float64)
        a99 = np.asarray(v99, dtype=np.float64)
        b95 = r_arr < a95
        b99 = r_arr < a99

        lr_uc95, p_uc95 = kupiec_pof_test(b95, 0.05)
        lr_ind95, lr_cc95, p_cc95 = christoffersen_cc_test(b95, 0.05)

        lr_uc99, p_uc99 = kupiec_pof_test(b99, 0.01)
        lr_ind99, lr_cc99, p_cc99 = christoffersen_cc_test(b99, 0.01)

        # Basel traffic light scaled per 250 trading days for 99% VaR
        scaled_250 = float(np.sum(b99)) * (250.0 / len(b99))
        basel = "Green" if scaled_250 <= 4.5 else ("Yellow" if scaled_250 <= 9.5 else "Red")

        return {
            "var95": {
                "breaches": int(np.sum(b95)),
                "breach_rate_pct": round(float(np.mean(b95) * 100.0), 2),
                "kupiec_lr": lr_uc95,
                "kupiec_p": p_uc95,
                "ind_lr": lr_ind95,
                "cc_lr": lr_cc95,
                "cc_p": p_cc95,
                "pinball_bps": round(quantile_pinball_loss(r_arr, a95, 0.05), 3),
            },
            "var99": {
                "breaches": int(np.sum(b99)),
                "breach_rate_pct": round(float(np.mean(b99) * 100.0), 2),
                "kupiec_lr": lr_uc99,
                "kupiec_p": p_uc99,
                "ind_lr": lr_ind99,
                "cc_lr": lr_cc99,
                "cc_p": p_cc99,
                "pinball_bps": round(quantile_pinball_loss(r_arr, a99, 0.01), 3),
                "basel_zone": basel,
            },
        }

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tickers": cols,
        "oos_start": oos_dates[0],
        "oos_end": oos_dates[-1],
        "oos_days": len(r_arr),
        "rolling_window": window,
        "normal_gbm": _eval_model(gbm_var95, gbm_var99),
        "garch_t": _eval_model(gt_var95, gt_var99),
    }


def render_markdown_section(res: dict[str, Any]) -> str:
    g = res["normal_gbm"]
    t = res["garch_t"]
    pin95_imp = (g["var95"]["pinball_bps"] - t["var95"]["pinball_bps"]) / max(g["var95"]["pinball_bps"], 1e-6) * 100.0
    pin99_imp = (g["var99"]["pinball_bps"] - t["var99"]["pinball_bps"]) / max(g["var99"]["pinball_bps"], 1e-6) * 100.0

    lines = [
        "## M3.3 — Institutional Out-of-Sample VaR Backtest (Kupiec POF & Christoffersen CC)",
        "",
        f"- **Evaluated at (UTC)**: `{res['evaluated_at']}`",
        f"- **Real Market Portfolio (Equal-Weight)**: `{', '.join(res['tickers'])}`",
        f"- **Walk-Forward Out-of-Sample Window**: `{res['oos_start']}` → `{res['oos_end']}` (**{res['oos_days']} OOS trading days**, rolling `{res['rolling_window']}d` calibration window, zero lookahead)",
        "",
        "### Out-of-Sample 95% & 99% VaR Statistical Calibration",
        "",
        "| Model & Confidence | Breaches (Target) | Breach Rate | Kupiec POF p-val (>0.05 pass) | Christoffersen CC p-val (>0.05 pass) | Quantile Pinball Loss (bps) | Basel Zone |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| Normal GBM — VaR(95%) | {g['var95']['breaches']} ({res['oos_days']*0.05:.1f}) | {g['var95']['breach_rate_pct']:.2f}% | {g['var95']['kupiec_p']:.4f} | {g['var95']['cc_p']:.4f} | {g['var95']['pinball_bps']:.3f} | — |",
        f"| **GARCH(1,1)+Student-t — VaR(95%)** | **{t['var95']['breaches']} ({res['oos_days']*0.05:.1f})** | **{t['var95']['breach_rate_pct']:.2f}%** | **{t['var95']['kupiec_p']:.4f}** | **{t['var95']['cc_p']:.4f}** | **{t['var95']['pinball_bps']:.3f}** ({pin95_imp:+.1f}%) | — |",
        f"| Normal GBM — VaR(99%) | {g['var99']['breaches']} ({res['oos_days']*0.01:.1f}) | {g['var99']['breach_rate_pct']:.2f}% | {g['var99']['kupiec_p']:.4f} | {g['var99']['cc_p']:.4f} | {g['var99']['pinball_bps']:.3f} | {g['var99']['basel_zone']} |",
        f"| **GARCH(1,1)+Student-t — VaR(99%)** | **{t['var99']['breaches']} ({res['oos_days']*0.01:.1f})** | **{t['var99']['breach_rate_pct']:.2f}%** | **{t['var99']['kupiec_p']:.4f}** | **{t['var99']['cc_p']:.4f}** | **{t['var99']['pinball_bps']:.3f}** ({pin99_imp:+.1f}%) | **{t['var99']['basel_zone']}** |",
        "",
    ]
    return "\n".join(lines)


def _upsert_benchmark_section(report_path: Path, marker: str, section_md: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else "# FundPilot Benchmarks & Ablation Reports\n\n"
    )
    if marker in existing:
        head, tail = existing.split(marker, 1)
        next_h2 = tail.find("\n## ")
        remainder = tail[next_h2 + 1 :] if next_h2 != -1 else ""
        updated = head.rstrip() + "\n\n" + section_md.strip() + ("\n\n" + remainder.lstrip() if remainder else "\n")
    else:
        updated = existing.rstrip() + "\n\n" + section_md.strip() + "\n"
    report_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run institutional out-of-sample VaR backtest.")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--window", type=int, default=250)
    parser.add_argument("--append-report", action="store_true")
    args = parser.parse_args()

    res = run_oos_var_backtest(period=args.period, window=args.window)
    md = render_markdown_section(res)
    print(md)
    if args.append_report:
        out = ROOT_DIR / "docs" / "BENCHMARKS.md"
        _upsert_benchmark_section(out, "## M3.3 — Institutional Out-of-Sample VaR Backtest", md)
        print(f"Updated report -> {out}")


if __name__ == "__main__":
    main()
