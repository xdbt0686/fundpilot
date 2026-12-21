"""Reproducible CPU vs RTX CUDA Monte Carlo & torch.profiler benchmark suite.

Measures:
  1. Statistical numerical parity between NumPy CPU, PyTorch CPU, and PyTorch CUDA (FP32 & FP16)
  2. Multi-scale throughput & speedup (10k / 50k / 100k paths × 252 trading days × 10 assets)
     with proper warm-up and multi-trial averaging
  3. 50,000-portfolio Efficient Frontier search speedup (CPU vs CUDA)
  4. torch.profiler operator-level CUDA/CPU breakdown

Run:
    python evals/cuda_benchmark.py --append-report
"""

from __future__ import annotations

import argparse
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fundpilot.quant.monte_carlo import (  # noqa: E402
    profile_cuda_monte_carlo,
    simulate_efficient_frontier,
    simulate_garch_t_mc,
    simulate_portfolio_mc,
)
from fundpilot.quant.risk_models import GarchTParams  # noqa: E402


def _make_realistic_garch_params(
    tickers: list[str],
    mu_daily: np.ndarray,
    cov_daily: np.ndarray,
    *,
    student_df: float = 5.5,
) -> GarchTParams:
    """Build realistic stationary GARCH(1,1) + Multivariate Student-t parameters from mu/cov."""
    n = len(tickers)
    long_var = np.clip(np.diag(cov_daily), 1e-8, None)
    std = np.sqrt(long_var)
    corr = np.clip(cov_daily / np.outer(std, std), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    alpha = np.full(n, 0.09, dtype=np.float64)
    beta = np.full(n, 0.87, dtype=np.float64)
    omega = (1.0 - alpha - beta) * long_var
    # Slight elevated current regime (1.15x unconditional variance)
    init_var = long_var * 1.15
    return GarchTParams(
        tickers=tickers,
        mean_daily=mu_daily,
        omega=omega,
        alpha=alpha,
        beta=beta,
        init_var=init_var,
        long_run_var=long_var,
        corr_matrix=corr,
        student_df=student_df,
        excess_kurtosis=round(6.0 / (student_df - 4.0), 2),
    )


def _make_realistic_portfolio(n_assets: int = 10) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build realistic daily return mean vector & positive-definite covariance matrix."""
    tickers = ["VUAG", "CSP1", "SWDA", "VWRP", "EQQQ", "IEEM", "NVDA", "AAPL", "BP.L", "BTC-USD"][
        :n_assets
    ]
    rng = np.random.default_rng(2026)
    ann_mu = np.linspace(0.06, 0.24, n_assets)
    ann_vol = np.linspace(0.14, 0.45, n_assets)

    # Correlated factor structure
    loadings = rng.normal(0.55, 0.2, size=(n_assets, 3))
    raw_corr = loadings @ loadings.T + np.diag(np.full(n_assets, 0.35))
    diag = np.sqrt(np.diag(raw_corr))
    corr = raw_corr / np.outer(diag, diag)

    cov_daily = np.outer(ann_vol, ann_vol) * corr / 252.0
    mu_daily = ann_mu / 252.0
    return tickers, mu_daily, cov_daily


def run_cuda_benchmark(
    path_counts: tuple[int, ...] = (10_000, 50_000, 100_000),
    trials: int = 3,
    horizon_days: int = 252,
) -> dict[str, Any]:
    import torch

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "N/A"
    tickers, mu, cov = _make_realistic_portfolio(10)

    # 1. Warm-up
    simulate_portfolio_mc(tickers, mu, cov, n_paths=5_000, horizon_days=horizon_days, backend="numpy")
    if has_cuda:
        simulate_portfolio_mc(tickers, mu, cov, n_paths=10_000, horizon_days=horizon_days, backend="torch_cuda", precision="fp32")
        simulate_portfolio_mc(tickers, mu, cov, n_paths=10_000, horizon_days=horizon_days, backend="torch_cuda", precision="fp16")

    # 2. Numerical parity check at 100k paths
    ref_np = simulate_portfolio_mc(tickers, mu, cov, n_paths=100_000, horizon_days=horizon_days, backend="numpy", seed=101)
    parity: dict[str, Any] = {
        "numpy_expected_return_pct": round(ref_np.expected_return_pct, 2),
        "numpy_var_95_pct": round(ref_np.var_95_pct, 2),
    }
    if has_cuda:
        ref_fp32 = simulate_portfolio_mc(
            tickers, mu, cov, n_paths=100_000, horizon_days=horizon_days, backend="torch_cuda", precision="fp32", seed=202
        )
        ref_fp16 = simulate_portfolio_mc(
            tickers, mu, cov, n_paths=100_000, horizon_days=horizon_days, backend="torch_cuda", precision="fp16", seed=303
        )
        parity.update(
            {
                "cuda_fp32_expected_return_pct": round(ref_fp32.expected_return_pct, 2),
                "cuda_fp32_var_95_pct": round(ref_fp32.var_95_pct, 2),
                "fp32_var_diff_pp": round(abs(ref_fp32.var_95_pct - ref_np.var_95_pct), 2),
                "cuda_fp16_expected_return_pct": round(ref_fp16.expected_return_pct, 2),
                "cuda_fp16_var_95_pct": round(ref_fp16.var_95_pct, 2),
                "fp16_var_diff_pp": round(abs(ref_fp16.var_95_pct - ref_np.var_95_pct), 2),
            }
        )

    # 3. Multi-scale latency & speedup benchmark
    scaling_rows: list[dict[str, Any]] = []
    for n_paths in path_counts:
        np_times = [
            simulate_portfolio_mc(
                tickers, mu, cov, n_paths=n_paths, horizon_days=horizon_days, backend="numpy", seed=10 + i
            ).elapsed_ms
            for i in range(trials)
        ]
        np_avg = sum(np_times) / len(np_times)
        row: dict[str, Any] = {
            "n_paths": n_paths,
            "numpy_ms": round(np_avg, 2),
        }

        if has_cuda:
            fp32_runs = [
                simulate_portfolio_mc(
                    tickers, mu, cov, n_paths=n_paths, horizon_days=horizon_days, backend="torch_cuda", precision="fp32", seed=20 + i
                )
                for i in range(trials)
            ]
            fp16_runs = [
                simulate_portfolio_mc(
                    tickers, mu, cov, n_paths=n_paths, horizon_days=horizon_days, backend="torch_cuda", precision="fp16", seed=30 + i
                )
                for i in range(trials)
            ]
            fp32_avg = sum(r.elapsed_ms for r in fp32_runs) / trials
            fp16_avg = sum(r.elapsed_ms for r in fp16_runs) / trials
            row.update(
                {
                    "cuda_fp32_ms": round(fp32_avg, 2),
                    "fp32_speedup": round(np_avg / max(fp32_avg, 1e-3), 2),
                    "fp32_vram_mb": round(max(r.peak_vram_mb for r in fp32_runs), 1),
                    "cuda_fp16_ms": round(fp16_avg, 2),
                    "fp16_speedup": round(np_avg / max(fp16_avg, 1e-3), 2),
                    "fp16_vram_mb": round(max(r.peak_vram_mb for r in fp16_runs), 1),
                }
            )
        scaling_rows.append(row)

    # 4. Efficient frontier benchmark (50k portfolios)
    ef_np = simulate_efficient_frontier(tickers, mu, cov, n_portfolios=50_000, backend="numpy", seed=42)
    frontier_bench: dict[str, Any] = {"n_portfolios": 50_000, "numpy_ms": ef_np["elapsed_ms"]}
    if has_cuda:
        simulate_efficient_frontier(tickers, mu, cov, n_portfolios=10_000, backend="torch_cuda", seed=1)  # warmup
        ef_cuda = simulate_efficient_frontier(tickers, mu, cov, n_portfolios=50_000, backend="torch_cuda", seed=42)
        frontier_bench["cuda_ms"] = ef_cuda["elapsed_ms"]
        frontier_bench["speedup"] = round(ef_np["elapsed_ms"] / max(ef_cuda["elapsed_ms"], 1e-3), 2)

    # 5. GARCH(1,1) + Multivariate Student-t CUDA benchmark & Normal GBM tail-risk gap
    garch_params = _make_realistic_garch_params(tickers, mu, cov, student_df=5.5)
    simulate_garch_t_mc(garch_params, n_paths=5_000, horizon_days=horizon_days, backend="numpy", seed=1)
    if has_cuda:
        simulate_garch_t_mc(garch_params, n_paths=10_000, horizon_days=horizon_days, backend="torch_cuda", precision="fp32", seed=2)
        simulate_garch_t_mc(garch_params, n_paths=10_000, horizon_days=horizon_days, backend="torch_cuda", precision="fp16", seed=3)

    garch_scaling: list[dict[str, Any]] = []
    for n_paths in path_counts:
        np_g_times = [
            simulate_garch_t_mc(
                garch_params, n_paths=n_paths, horizon_days=horizon_days, backend="numpy", seed=100 + i
            ).elapsed_ms
            for i in range(trials)
        ]
        np_g_avg = sum(np_g_times) / len(np_g_times)
        grow: dict[str, Any] = {"n_paths": n_paths, "numpy_ms": round(np_g_avg, 2)}
        if has_cuda:
            g_fp32_runs = [
                simulate_garch_t_mc(
                    garch_params, n_paths=n_paths, horizon_days=horizon_days, backend="torch_cuda", precision="fp32", seed=200 + i
                )
                for i in range(trials)
            ]
            g_fp16_runs = [
                simulate_garch_t_mc(
                    garch_params, n_paths=n_paths, horizon_days=horizon_days, backend="torch_cuda", precision="fp16", seed=300 + i
                )
                for i in range(trials)
            ]
            g_fp32_avg = sum(r.elapsed_ms for r in g_fp32_runs) / trials
            g_fp16_avg = sum(r.elapsed_ms for r in g_fp16_runs) / trials
            grow.update(
                {
                    "cuda_fp32_ms": round(g_fp32_avg, 2),
                    "fp32_speedup": round(np_g_avg / max(g_fp32_avg, 1e-3), 2),
                    "fp32_vram_mb": round(max(r.peak_vram_mb for r in g_fp32_runs), 1),
                    "cuda_fp16_ms": round(g_fp16_avg, 2),
                    "fp16_speedup": round(np_g_avg / max(g_fp16_avg, 1e-3), 2),
                    "fp16_vram_mb": round(max(r.peak_vram_mb for r in g_fp16_runs), 1),
                }
            )
        garch_scaling.append(grow)

    garch_tail_ref = simulate_garch_t_mc(
        garch_params,
        n_paths=100_000,
        horizon_days=horizon_days,
        backend="torch_cuda" if has_cuda else "numpy",
        precision="fp32",
        seed=777,
    )
    tail_comparison = {
        "student_df": garch_params.student_df,
        "normal_var_95_pct": round(ref_np.var_95_pct, 2),
        "normal_cvar_95_pct": round(ref_np.cvar_95_pct, 2),
        "normal_var_99_pct": round(ref_np.var_99_pct, 2),
        "normal_p95_mdd_pct": round(ref_np.p95_max_drawdown_pct, 2),
        "garch_t_var_95_pct": round(garch_tail_ref.var_95_pct, 2),
        "garch_t_cvar_95_pct": round(garch_tail_ref.cvar_95_pct, 2),
        "garch_t_var_99_pct": round(garch_tail_ref.var_99_pct, 2),
        "garch_t_p95_mdd_pct": round(garch_tail_ref.p95_max_drawdown_pct, 2),
        "cvar_gap_pp": round(garch_tail_ref.cvar_95_pct - ref_np.cvar_95_pct, 2),
        "var99_gap_pp": round(garch_tail_ref.var_99_pct - ref_np.var_99_pct, 2),
    }

    # 6. torch.profiler operator breakdown
    profiler_ops = (
        profile_cuda_monte_carlo(tickers, mu, cov, n_paths=50_000, horizon_days=horizon_days, precision="fp32", top_n=8)
        if has_cuda
        else []
    )

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": has_cuda,
        "gpu_name": gpu_name,
        "horizon_days": horizon_days,
        "n_assets": len(tickers),
        "trials": trials,
        "parity": parity,
        "scaling": scaling_rows,
        "garch_t_scaling": garch_scaling,
        "tail_comparison": tail_comparison,
        "efficient_frontier": frontier_bench,
        "profiler_ops": profiler_ops,
    }


def render_markdown_section(res: dict[str, Any]) -> str:
    lines = [
        "## M3.1 — CUDA Monte Carlo Portfolio Risk & `torch.profiler` Benchmark",
        "",
        f"- **Evaluated at (UTC)**: `{res['evaluated_at']}`",
        f"- **Environment**: Python `{res['python']}` · PyTorch `{res['torch_version']}` · GPU: `{res['gpu_name']}`",
        f"- **Workload**: {res['n_assets']} correlated assets × {res['horizon_days']} trading days (Cholesky GBM + Pathwise Max-Drawdown, avg of {res['trials']} trials after warm-up)",
        "",
        "### Multi-Scale Throughput & Speedup (CPU NumPy vs RTX CUDA)",
        "",
        "| Paths | NumPy CPU (ms) | CUDA FP32 (ms) | FP32 Speedup | FP32 Peak VRAM | CUDA FP16 (ms) | FP16 Speedup | FP16 Peak VRAM |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res["scaling"]:
        if "cuda_fp32_ms" in r:
            lines.append(
                f"| {r['n_paths']:,} | {r['numpy_ms']:.2f} | {r['cuda_fp32_ms']:.2f} | **{r['fp32_speedup']:.1f}x** | "
                f"{r['fp32_vram_mb']:.1f} MB | {r['cuda_fp16_ms']:.2f} | **{r['fp16_speedup']:.1f}x** | {r['fp16_vram_mb']:.1f} MB |"
            )
        else:
            lines.append(f"| {r['n_paths']:,} | {r['numpy_ms']:.2f} | N/A | N/A | N/A | N/A | N/A | N/A |")

    p = res["parity"]
    ef = res["efficient_frontier"]
    lines.extend(
        [
            "",
            "### Numerical Parity Verification (100,000 paths)",
            "",
            f"- **NumPy CPU**: Expected Return `{p['numpy_expected_return_pct']}%`, VaR(95%) `{p['numpy_var_95_pct']}%`",
        ]
    )
    if "cuda_fp32_var_95_pct" in p:
        lines.append(
            f"- **CUDA FP32**: Expected Return `{p['cuda_fp32_expected_return_pct']}%`, VaR(95%) `{p['cuda_fp32_var_95_pct']}%` (|ΔVaR| = `{p['fp32_var_diff_pp']} pp`)"
        )
        lines.append(
            f"- **CUDA FP16**: Expected Return `{p['cuda_fp16_expected_return_pct']}%`, VaR(95%) `{p['cuda_fp16_var_95_pct']}%` (|ΔVaR| = `{p['fp16_var_diff_pp']} pp`)"
        )

    if res.get("garch_t_scaling"):
        lines.extend(
            [
                "",
                "### Institutional Model: GARCH(1,1) + Multivariate Student-t (`ν=5.5`) Throughput & VRAM",
                "",
                "| Paths | NumPy CPU (ms) | CUDA FP32 (ms) | FP32 Speedup | FP32 Peak VRAM | CUDA FP16 (ms) | FP16 Speedup | FP16 Peak VRAM |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in res["garch_t_scaling"]:
            if "cuda_fp32_ms" in r:
                lines.append(
                    f"| {r['n_paths']:,} | {r['numpy_ms']:.2f} | {r['cuda_fp32_ms']:.2f} | **{r['fp32_speedup']:.1f}x** | "
                    f"{r['fp32_vram_mb']:.1f} MB | {r['cuda_fp16_ms']:.2f} | **{r['fp16_speedup']:.1f}x** | {r['fp16_vram_mb']:.1f} MB |"
                )
            else:
                lines.append(f"| {r['n_paths']:,} | {r['numpy_ms']:.2f} | N/A | N/A | N/A | N/A | N/A | N/A |")

    tc = res.get("tail_comparison")
    if tc:
        lines.extend(
            [
                "",
                f"### Fat-Tail Risk Gap: Normal GBM vs. GARCH(1,1) + Student-t (`ν={tc['student_df']}`, 100k paths × {res['horizon_days']}d)",
                "",
                "| Risk Metric | Normal GBM | GARCH(1,1) + Student-t | Underestimation Gap |",
                "|---|---:|---:|---:|",
                f"| VaR (95%) | {tc['normal_var_95_pct']:.2f}% | {tc['garch_t_var_95_pct']:.2f}% | {tc['garch_t_var_95_pct'] - tc['normal_var_95_pct']:+.2f} pp |",
                f"| **CVaR / ES (95%)** | {tc['normal_cvar_95_pct']:.2f}% | **{tc['garch_t_cvar_95_pct']:.2f}%** | **{tc['cvar_gap_pp']:+.2f} pp** |",
                f"| **VaR (99%)** | {tc['normal_var_99_pct']:.2f}% | **{tc['garch_t_var_99_pct']:.2f}%** | **{tc['var99_gap_pp']:+.2f} pp** |",
                f"| P95 Max Drawdown | {tc['normal_p95_mdd_pct']:.2f}% | {tc['garch_t_p95_mdd_pct']:.2f}% | {tc['garch_t_p95_mdd_pct'] - tc['normal_p95_mdd_pct']:+.2f} pp |",
            ]
        )

    lines.extend(["", "### Efficient Frontier Search (50,000 Long-Only Portfolios)", ""])
    if "cuda_ms" in ef:
        lines.append(
            f"- **NumPy CPU**: `{ef['numpy_ms']:.2f} ms` → **RTX CUDA**: `{ef['cuda_ms']:.2f} ms` (**{ef['speedup']:.1f}x speedup**)"
        )
    else:
        lines.append(f"- **NumPy CPU**: `{ef['numpy_ms']:.2f} ms`")

    if res["profiler_ops"]:
        lines.extend(
            [
                "",
                "### `torch.profiler` Top CUDA Operators (50,000 paths × 252d, FP32)",
                "",
                "| Operator | Calls | Self CUDA (ms) | Self CPU (ms) |",
                "|---|---:|---:|---:|",
            ]
        )
        for op in res["profiler_ops"]:
            lines.append(f"| `{op['op']}` | {op['calls']} | {op['cuda_ms']:.3f} | {op['cpu_ms']:.3f} |")

    lines.append("")
    return "\n".join(lines)


def _upsert_benchmark_section(report_path: Path, marker: str, section_md: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else "# FundPilot Benchmarks & Ablation Reports\n\n"
    if marker in existing:
        head, tail = existing.split(marker, 1)
        next_h2 = tail.find("\n## ")
        remainder = tail[next_h2 + 1 :] if next_h2 != -1 else ""
        updated = head.rstrip() + "\n\n" + section_md.strip() + ("\n\n" + remainder.lstrip() if remainder else "\n")
    else:
        updated = existing.rstrip() + "\n\n" + section_md.strip() + "\n"
    report_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FundPilot CUDA Monte Carlo & profiler benchmark.")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--append-report", action="store_true", help="Upsert M3.1 section into docs/BENCHMARKS.md")
    args = parser.parse_args()

    res = run_cuda_benchmark(trials=args.trials)
    md = render_markdown_section(res)
    print(md)
    if args.append_report:
        out = ROOT_DIR / "docs" / "BENCHMARKS.md"
        _upsert_benchmark_section(out, "## M3.1 — CUDA Monte Carlo", md)
        print(f"Updated report -> {out}")


if __name__ == "__main__":
    main()
