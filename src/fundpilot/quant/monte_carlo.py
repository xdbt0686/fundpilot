"""CPU (NumPy) and GPU (PyTorch CUDA) correlated Monte Carlo portfolio risk engine.

Implements:
  - Correlated multi-asset Geometric Brownian Motion via Cholesky decomposition (Sigma = L L^T)
  - Pathwise VaR (95% / 99%), CVaR (Expected Shortfall), and running-max Drawdown distribution
  - Large-scale Efficient Frontier search (Max-Sharpe & Min-Volatility weights)
  - Chunked GPU execution to stay safely inside 8 GB VRAM budgets (RTX 4060 Laptop)
  - torch.profiler operator breakdown helper for genuine GPU bottleneck analysis
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from fundpilot.quant.risk_models import GarchTParams

logger = logging.getLogger(__name__)

BackendType = Literal["auto", "numpy", "torch_cpu", "torch_cuda"]
PrecisionType = Literal["fp32", "fp16"]
SimModelType = Literal["garch_t", "normal_gbm"]

TRADING_DAYS = 252


@dataclass
class MonteCarloResult:
    tickers: list[str]
    weights: list[float]
    backend_used: str
    device_name: str
    precision: str
    n_paths: int
    horizon_days: int
    expected_return_pct: float
    median_return_pct: float
    volatility_pct: float
    var_95_pct: float
    var_99_pct: float
    cvar_95_pct: float
    cvar_99_pct: float
    mean_max_drawdown_pct: float
    p95_max_drawdown_pct: float
    prob_loss_pct: float
    percentiles_pct: dict[str, float]
    elapsed_ms: float
    peak_vram_mb: float = 0.0
    model_type: str = "normal_gbm"
    student_df: float | None = None
    tail_asset_returns: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tickers": self.tickers,
            "weights": [round(w, 4) for w in self.weights],
            "model_type": self.model_type,
            "student_df": round(self.student_df, 2) if self.student_df is not None else None,
            "backend_used": self.backend_used,
            "device_name": self.device_name,
            "precision": self.precision,
            "n_paths": self.n_paths,
            "horizon_days": self.horizon_days,
            "expected_return_pct": round(self.expected_return_pct, 2),
            "median_return_pct": round(self.median_return_pct, 2),
            "volatility_pct": round(self.volatility_pct, 2),
            "var_95_pct": round(self.var_95_pct, 2),
            "var_99_pct": round(self.var_99_pct, 2),
            "cvar_95_pct": round(self.cvar_95_pct, 2),
            "cvar_99_pct": round(self.cvar_99_pct, 2),
            "mean_max_drawdown_pct": round(self.mean_max_drawdown_pct, 2),
            "p95_max_drawdown_pct": round(self.p95_max_drawdown_pct, 2),
            "prob_loss_pct": round(self.prob_loss_pct, 2),
            "percentiles_pct": {k: round(v, 2) for k, v in self.percentiles_pct.items()},
            "elapsed_ms": round(self.elapsed_ms, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
        }


def _normalize_weights(n_assets: int, weights: list[float] | None) -> np.ndarray:
    if weights is None or len(weights) != n_assets:
        return np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    if total <= 0:
        return np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    return w / total


def _regularize_cov(cov: np.ndarray) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    eps = 1e-8
    for _ in range(5):
        try:
            np.linalg.cholesky(sym + eps * np.eye(sym.shape[0]))
            return sym + eps * np.eye(sym.shape[0])
        except np.linalg.LinAlgError:
            eps *= 10.0
    # Final fallback: project eigenvalues to positive floor
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 1e-7, None)
    return (eigvecs * eigvals) @ eigvecs.T


def _resolve_backend(backend: BackendType) -> tuple[str, str]:
    """Select execution backend with seamless CPU fallback when CUDA is unavailable."""
    if backend == "numpy":
        return "numpy", "cpu"
    try:
        import torch

        has_cuda = torch.cuda.is_available()
        if backend == "torch_cuda":
            if has_cuda:
                return "torch_cuda", torch.cuda.get_device_name(0)
            logger.warning("torch_cuda requested but CUDA unavailable; falling back to torch_cpu")
            return "torch_cpu", "cpu"
        if backend == "torch_cpu":
            return "torch_cpu", "cpu"
        # auto
        if has_cuda:
            return "torch_cuda", torch.cuda.get_device_name(0)
        return "numpy", "cpu"
    except ImportError:
        return "numpy", "cpu"


def _summarize_paths(
    terminal_returns: np.ndarray,
    max_drawdowns: np.ndarray,
    *,
    tickers: list[str],
    weights: np.ndarray,
    backend_used: str,
    device_name: str,
    precision: str,
    horizon_days: int,
    elapsed_ms: float,
    peak_vram_mb: float,
    model_type: str = "normal_gbm",
    student_df: float | None = None,
    asset_terminal_returns: np.ndarray | None = None,
) -> MonteCarloResult:
    p5 = float(np.percentile(terminal_returns, 5))
    p1 = float(np.percentile(terminal_returns, 1))
    p25 = float(np.percentile(terminal_returns, 25))
    p50 = float(np.percentile(terminal_returns, 50))
    p75 = float(np.percentile(terminal_returns, 75))
    p95 = float(np.percentile(terminal_returns, 95))

    tail_mask_95 = terminal_returns <= p5
    tail_95 = terminal_returns[tail_mask_95]
    tail_99 = terminal_returns[terminal_returns <= p1]
    cvar_95 = float(tail_95.mean()) if tail_95.size else p5
    cvar_99 = float(tail_99.mean()) if tail_99.size else p1

    tail_assets = (
        asset_terminal_returns[tail_mask_95]
        if asset_terminal_returns is not None and asset_terminal_returns.shape[0] == terminal_returns.shape[0]
        else None
    )

    return MonteCarloResult(
        tickers=tickers,
        weights=weights.tolist(),
        backend_used=backend_used,
        device_name=device_name,
        precision=precision,
        n_paths=int(terminal_returns.size),
        horizon_days=horizon_days,
        expected_return_pct=float(terminal_returns.mean()) * 100.0,
        median_return_pct=p50 * 100.0,
        volatility_pct=float(terminal_returns.std()) * 100.0,
        var_95_pct=-p5 * 100.0,
        var_99_pct=-p1 * 100.0,
        cvar_95_pct=-cvar_95 * 100.0,
        cvar_99_pct=-cvar_99 * 100.0,
        mean_max_drawdown_pct=float(max_drawdowns.mean()) * 100.0,
        p95_max_drawdown_pct=float(np.percentile(max_drawdowns, 5)) * 100.0,
        prob_loss_pct=float((terminal_returns < 0.0).mean()) * 100.0,
        percentiles_pct={
            "p1": p1 * 100.0,
            "p5": p5 * 100.0,
            "p25": p25 * 100.0,
            "p50": p50 * 100.0,
            "p75": p75 * 100.0,
            "p95": p95 * 100.0,
        },
        elapsed_ms=elapsed_ms,
        peak_vram_mb=peak_vram_mb,
        model_type=model_type,
        student_df=student_df,
        tail_asset_returns=tail_assets,
    )


def _simulate_numpy(
    mu: np.ndarray,
    chol: np.ndarray,
    weights: np.ndarray,
    n_paths: int,
    horizon_days: int,
    seed: int,
    chunk_size: int = 25_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlated GBM simulation on CPU via chunked NumPy arrays."""
    rng = np.random.default_rng(seed)
    n_assets = mu.shape[0]
    drift = (mu - 0.5 * np.sum(chol * chol, axis=1)).astype(np.float32)
    chol_t = chol.T.astype(np.float32)
    w_f32 = weights.astype(np.float32)

    term_chunks: list[np.ndarray] = []
    mdd_chunks: list[np.ndarray] = []

    for start in range(0, n_paths, chunk_size):
        bs = min(chunk_size, n_paths - start)
        # Standard normal shocks: (bs, horizon, n_assets)
        z = rng.standard_normal((bs, horizon_days, n_assets), dtype=np.float32)
        daily_log_ret = z @ chol_t + drift  # (bs, horizon, n_assets)
        # Portfolio daily simple return approximation from asset log returns
        asset_simple = np.expm1(daily_log_ret)
        port_daily = asset_simple @ w_f32  # (bs, horizon)
        wealth = np.cumprod(1.0 + port_daily, axis=1)
        running_max = np.maximum.accumulate(np.maximum(wealth, 1.0), axis=1)
        drawdowns = (wealth - running_max) / running_max
        term_chunks.append(wealth[:, -1] - 1.0)
        mdd_chunks.append(drawdowns.min(axis=1))

    return np.concatenate(term_chunks), np.concatenate(mdd_chunks)


def _simulate_torch(
    mu: np.ndarray,
    chol: np.ndarray,
    weights: np.ndarray,
    n_paths: int,
    horizon_days: int,
    seed: int,
    device_str: str,
    precision: PrecisionType,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Correlated GBM simulation on PyTorch CPU or CUDA with chunked VRAM safety."""
    import torch

    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    compute_dtype = torch.float16 if (is_cuda and precision == "fp16") else torch.float32

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    n_assets = mu.shape[0]
    drift_np = mu - 0.5 * np.sum(chol * chol, axis=1)

    with torch.no_grad():
        chol_t = torch.tensor(chol.T, dtype=compute_dtype, device=device)
        drift = torch.tensor(drift_np, dtype=compute_dtype, device=device)
        w = torch.tensor(weights, dtype=torch.float32, device=device)

        term_list: list[torch.Tensor] = []
        mdd_list: list[torch.Tensor] = []

        for start in range(0, n_paths, chunk_size):
            bs = min(chunk_size, n_paths - start)
            z = torch.randn((bs, horizon_days, n_assets), generator=gen, device=device, dtype=compute_dtype)
            # Correlated asset log returns in FP16/FP32, then accumulate wealth in FP32 for stability
            daily_log_ret = torch.matmul(z, chol_t) + drift
            port_daily = torch.matmul(torch.expm1(daily_log_ret.float()), w)
            # Accumulate wealth in log-space (faster & numerically stable on CUDA vs cumprod)
            log_wealth = torch.cumsum(torch.log1p(torch.clamp(port_daily, min=-0.99)), dim=1)
            wealth = torch.exp(log_wealth)
            running_max = torch.cummax(torch.clamp(wealth, min=1.0), dim=1).values
            drawdowns = (wealth - running_max) / running_max

            term_list.append(wealth[:, -1] - 1.0)
            mdd_list.append(drawdowns.min(dim=1).values)

        terminal_all = torch.cat(term_list, dim=0)
        mdd_all = torch.cat(mdd_list, dim=0)

        if is_cuda:
            torch.cuda.synchronize(device)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0

        term_np = terminal_all.cpu().numpy()
        mdd_np = mdd_all.cpu().numpy()

    if is_cuda:
        del chol_t, drift, w, terminal_all, mdd_all, term_list, mdd_list
        torch.cuda.empty_cache()

    return term_np, mdd_np, peak_vram_mb


def simulate_portfolio_mc(
    tickers: list[str],
    mean_daily_returns: np.ndarray,
    cov_daily: np.ndarray,
    *,
    weights: list[float] | None = None,
    n_paths: int = 100_000,
    horizon_days: int = TRADING_DAYS,
    backend: BackendType = "auto",
    precision: PrecisionType = "fp32",
    seed: int = 42,
    chunk_size: int = 50_000,
) -> MonteCarloResult:
    """Run correlated multi-asset Monte Carlo VaR/CVaR/Drawdown simulation."""
    n_assets = len(tickers)
    if n_assets == 0:
        raise ValueError("tickers cannot be empty")

    mu = np.asarray(mean_daily_returns, dtype=np.float64).reshape(n_assets)
    cov = _regularize_cov(np.asarray(cov_daily, dtype=np.float64).reshape(n_assets, n_assets))
    chol = np.linalg.cholesky(cov)
    w = _normalize_weights(n_assets, weights)

    resolved_backend, device_name = _resolve_backend(backend)
    actual_precision = precision if resolved_backend == "torch_cuda" else "fp32"

    t0 = time.perf_counter()
    peak_vram_mb = 0.0
    if resolved_backend == "numpy":
        term_np, mdd_np = _simulate_numpy(mu, chol, w, n_paths, horizon_days, seed, chunk_size=min(chunk_size, 25_000))
    else:
        device_str = "cuda" if resolved_backend == "torch_cuda" else "cpu"
        term_np, mdd_np, peak_vram_mb = _simulate_torch(
            mu, chol, w, n_paths, horizon_days, seed, device_str, actual_precision, chunk_size=chunk_size
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return _summarize_paths(
        term_np,
        mdd_np,
        tickers=list(tickers),
        weights=w,
        backend_used=resolved_backend,
        device_name=device_name,
        precision=actual_precision,
        horizon_days=horizon_days,
        elapsed_ms=elapsed_ms,
        peak_vram_mb=peak_vram_mb,
        model_type="normal_gbm",
    )


def _simulate_garch_t_numpy(
    params: GarchTParams,
    chol_corr: np.ndarray,
    weights: np.ndarray,
    n_paths: int,
    horizon_days: int,
    seed: int,
    chunk_size: int = 20_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU NumPy Multivariate Student-t + GARCH(1,1) dynamic volatility simulator."""
    rng = np.random.default_rng(seed)
    n_assets = len(params.tickers)
    nu = max(float(params.student_df), 4.2)

    mu = params.mean_daily.astype(np.float32)
    omega = params.omega.astype(np.float32)
    alpha = params.alpha.astype(np.float32)
    beta = params.beta.astype(np.float32)
    init_var = params.init_var.astype(np.float32)
    chol_t = chol_corr.T.astype(np.float32)
    w_f32 = weights.astype(np.float32)

    term_list: list[np.ndarray] = []
    mdd_list: list[np.ndarray] = []
    asset_term_list: list[np.ndarray] = []

    for start in range(0, n_paths, chunk_size):
        bs = min(chunk_size, n_paths - start)
        h = np.broadcast_to(init_var[None, :], (bs, n_assets)).copy()
        log_wealth = np.zeros(bs, dtype=np.float32)
        running_max = np.ones(bs, dtype=np.float32)
        min_dd = np.zeros(bs, dtype=np.float32)
        asset_cum_log = np.zeros((bs, n_assets), dtype=np.float32)

        for _ in range(horizon_days):
            z = rng.standard_normal((bs, n_assets), dtype=np.float32)
            # Shared chi-square scaling creates realistic cross-asset tail dependence
            chi2 = rng.chisquare(nu, size=(bs, 1)).astype(np.float32)
            t_scale = np.sqrt((nu - 2.0) / np.maximum(chi2, 1e-4)).astype(np.float32)
            eps = (z @ chol_t) * t_scale  # Unit-variance correlated Student-t shocks

            sigma = np.sqrt(np.maximum(h, 1e-10))
            shock = sigma * eps
            r_log = np.clip(mu - 0.5 * h + shock, -0.85, 0.85)
            h = np.clip(omega + alpha * (shock * shock) + beta * h, 1e-10, 0.25)

            asset_cum_log += r_log
            port_daily = np.expm1(r_log) @ w_f32
            log_wealth += np.log1p(np.clip(port_daily, -0.95, 5.0))
            wealth = np.exp(log_wealth)
            running_max = np.maximum(running_max, wealth)
            dd = (wealth - running_max) / running_max
            min_dd = np.minimum(min_dd, dd)

        term_list.append(np.expm1(log_wealth))
        mdd_list.append(min_dd)
        asset_term_list.append(np.expm1(np.clip(asset_cum_log, -5.0, 5.0)))

    return np.concatenate(term_list), np.concatenate(mdd_list), np.concatenate(asset_term_list, axis=0)


def _simulate_garch_t_torch(
    params: GarchTParams,
    chol_corr: np.ndarray,
    weights: np.ndarray,
    n_paths: int,
    horizon_days: int,
    seed: int,
    device_str: str,
    precision: PrecisionType,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """PyTorch CPU/CUDA Multivariate Student-t + GARCH(1,1) dynamic volatility simulator.

    Day-by-day GARCH state recursion updates all chunk paths simultaneously on GPU,
    eliminating the (paths, horizon, assets) 3D tensor allocation and keeping VRAM minimal.
    """
    import torch

    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    shock_dtype = torch.float16 if (is_cuda and precision == "fp16") else torch.float32
    nu = max(float(params.student_df), 4.2)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    torch.manual_seed(seed)
    if is_cuda:
        torch.cuda.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    n_assets = len(params.tickers)
    gamma_dist = torch.distributions.Gamma(
        torch.tensor(nu * 0.5, dtype=torch.float32, device=device),
        torch.tensor(0.5, dtype=torch.float32, device=device),
    )

    with torch.no_grad():
        mu = torch.tensor(params.mean_daily, dtype=torch.float32, device=device)
        omega = torch.tensor(params.omega, dtype=torch.float32, device=device)
        alpha = torch.tensor(params.alpha, dtype=torch.float32, device=device)
        beta = torch.tensor(params.beta, dtype=torch.float32, device=device)
        init_var = torch.tensor(params.init_var, dtype=torch.float32, device=device)
        chol_t = torch.tensor(chol_corr.T, dtype=shock_dtype, device=device)
        w = torch.tensor(weights, dtype=torch.float32, device=device)

        term_list: list[torch.Tensor] = []
        mdd_list: list[torch.Tensor] = []
        asset_term_list: list[torch.Tensor] = []

        for start in range(0, n_paths, chunk_size):
            bs = min(chunk_size, n_paths - start)
            h = init_var.unsqueeze(0).expand(bs, n_assets).clone()
            log_wealth = torch.zeros(bs, dtype=torch.float32, device=device)
            running_max = torch.ones(bs, dtype=torch.float32, device=device)
            min_dd = torch.zeros(bs, dtype=torch.float32, device=device)
            asset_cum_log = torch.zeros((bs, n_assets), dtype=torch.float32, device=device)

            # Pre-sample all chi-square tail scalars on GPU in one vectorized call
            chi2_all = gamma_dist.sample((horizon_days, bs, 1)).clamp_(min=1e-4)
            t_scale_all = torch.sqrt((nu - 2.0) / chi2_all)

            for day in range(horizon_days):
                z = torch.randn((bs, n_assets), generator=gen, device=device, dtype=shock_dtype)
                eps = torch.matmul(z, chol_t).float() * t_scale_all[day]
                sigma = torch.sqrt(h.clamp_(min=1e-10))
                shock = sigma * eps
                r_log = torch.clamp(mu - 0.5 * h + shock, min=-0.85, max=0.85)
                h = torch.clamp(omega + alpha * (shock * shock) + beta * h, min=1e-10, max=0.25)

                asset_cum_log.add_(r_log)
                port_daily = torch.matmul(torch.expm1(r_log), w)
                log_wealth.add_(torch.log1p(torch.clamp(port_daily, min=-0.95, max=5.0)))
                wealth = torch.exp(log_wealth)
                running_max = torch.maximum(running_max, wealth)
                dd = (wealth - running_max) / running_max
                min_dd = torch.minimum(min_dd, dd)

            term_list.append(torch.expm1(log_wealth))
            mdd_list.append(min_dd)
            asset_term_list.append(torch.expm1(torch.clamp(asset_cum_log, min=-5.0, max=5.0)))

        term_all = torch.cat(term_list, dim=0)
        mdd_all = torch.cat(mdd_list, dim=0)
        asset_all = torch.cat(asset_term_list, dim=0)

        if is_cuda:
            torch.cuda.synchronize(device)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0

        term_np = term_all.cpu().numpy()
        mdd_np = mdd_all.cpu().numpy()
        asset_np = asset_all.cpu().numpy()

    if is_cuda:
        del mu, omega, alpha, beta, init_var, chol_t, w, term_all, mdd_all, asset_all
        torch.cuda.empty_cache()

    return term_np, mdd_np, asset_np, peak_vram_mb


def simulate_garch_t_mc(
    params: GarchTParams,
    *,
    weights: list[float] | None = None,
    n_paths: int = 100_000,
    horizon_days: int = TRADING_DAYS,
    backend: BackendType = "auto",
    precision: PrecisionType = "fp32",
    seed: int = 42,
    chunk_size: int = 50_000,
) -> MonteCarloResult:
    """Run institutional Multivariate Student-t + GARCH(1,1) Monte Carlo portfolio risk simulation."""
    n_assets = len(params.tickers)
    if n_assets == 0:
        raise ValueError("GarchTParams.tickers cannot be empty")

    corr_reg = _regularize_cov(params.corr_matrix)
    # Re-normalize diagonal to 1 after tiny regularization
    d = np.sqrt(np.diag(corr_reg))
    corr_reg = corr_reg / np.outer(d, d)
    chol_corr = np.linalg.cholesky(corr_reg)
    w = _normalize_weights(n_assets, weights)

    resolved_backend, device_name = _resolve_backend(backend)
    actual_precision = precision if resolved_backend == "torch_cuda" else "fp32"

    t0 = time.perf_counter()
    peak_vram_mb = 0.0
    if resolved_backend == "numpy":
        term_np, mdd_np, asset_np = _simulate_garch_t_numpy(
            params, chol_corr, w, n_paths, horizon_days, seed, chunk_size=min(chunk_size, 20_000)
        )
    else:
        device_str = "cuda" if resolved_backend == "torch_cuda" else "cpu"
        term_np, mdd_np, asset_np, peak_vram_mb = _simulate_garch_t_torch(
            params, chol_corr, w, n_paths, horizon_days, seed, device_str, actual_precision, chunk_size=chunk_size
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return _summarize_paths(
        term_np,
        mdd_np,
        tickers=list(params.tickers),
        weights=w,
        backend_used=resolved_backend,
        device_name=device_name,
        precision=actual_precision,
        horizon_days=horizon_days,
        elapsed_ms=elapsed_ms,
        peak_vram_mb=peak_vram_mb,
        model_type="garch_t",
        student_df=params.student_df,
        asset_terminal_returns=asset_np,
    )


def simulate_efficient_frontier(
    tickers: list[str],
    mean_daily_returns: np.ndarray,
    cov_daily: np.ndarray,
    *,
    n_portfolios: int = 50_000,
    risk_free_rate: float = 0.04,
    backend: BackendType = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Search random long-only portfolios on GPU/CPU to find Max-Sharpe and Min-Vol allocations."""
    n_assets = len(tickers)
    mu_ann = np.asarray(mean_daily_returns, dtype=np.float64).reshape(n_assets) * TRADING_DAYS
    cov_ann = _regularize_cov(np.asarray(cov_daily, dtype=np.float64).reshape(n_assets, n_assets)) * TRADING_DAYS

    resolved_backend, device_name = _resolve_backend(backend)
    t0 = time.perf_counter()

    if resolved_backend == "numpy":
        rng = np.random.default_rng(seed)
        raw = rng.exponential(1.0, size=(n_portfolios, n_assets)).astype(np.float32)
        w = raw / raw.sum(axis=1, keepdims=True)
        mu_f = mu_ann.astype(np.float32)
        cov_f = cov_ann.astype(np.float32)
        rets = w @ mu_f
        vols = np.sqrt(np.maximum(np.sum((w @ cov_f) * w, axis=1), 1e-12))
        sharpes = (rets - risk_free_rate) / vols

        best_sharpe_idx = int(np.argmax(sharpes))
        min_vol_idx = int(np.argmin(vols))
        w_sharpe = w[best_sharpe_idx].tolist()
        w_minvol = w[min_vol_idx].tolist()
        r_sharpe, v_sharpe, s_sharpe = float(rets[best_sharpe_idx]), float(vols[best_sharpe_idx]), float(sharpes[best_sharpe_idx])
        r_minvol, v_minvol, s_minvol = float(rets[min_vol_idx]), float(vols[min_vol_idx]), float(sharpes[min_vol_idx])
    else:
        import torch

        device = torch.device("cuda" if resolved_backend == "torch_cuda" else "cpu")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        with torch.no_grad():
            # Exponential(1) via -log(U) gives exact Dirichlet(1,...,1) uniform simplex sampling on GPU
            u = torch.rand((n_portfolios, n_assets), generator=gen, device=device, dtype=torch.float32).clamp_(min=1e-7)
            raw = -torch.log(u)
            w = raw / raw.sum(dim=1, keepdim=True)
            mu_t = torch.tensor(mu_ann, dtype=torch.float32, device=device)
            cov_t = torch.tensor(cov_ann, dtype=torch.float32, device=device)

            rets = torch.matmul(w, mu_t)
            vols = torch.sqrt(torch.clamp(torch.sum(torch.matmul(w, cov_t) * w, dim=1), min=1e-12))
            sharpes = (rets - risk_free_rate) / vols

            best_sharpe_idx = int(torch.argmax(sharpes).item())
            min_vol_idx = int(torch.argmin(vols).item())

            w_sharpe = w[best_sharpe_idx].cpu().tolist()
            w_minvol = w[min_vol_idx].cpu().tolist()
            r_sharpe, v_sharpe, s_sharpe = (
                float(rets[best_sharpe_idx].item()),
                float(vols[best_sharpe_idx].item()),
                float(sharpes[best_sharpe_idx].item()),
            )
            r_minvol, v_minvol, s_minvol = (
                float(rets[min_vol_idx].item()),
                float(vols[min_vol_idx].item()),
                float(sharpes[min_vol_idx].item()),
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "backend_used": resolved_backend,
        "device_name": device_name,
        "n_portfolios": n_portfolios,
        "elapsed_ms": round(elapsed_ms, 2),
        "max_sharpe": {
            "weights": {t: round(float(wt), 4) for t, wt in zip(tickers, w_sharpe, strict=True)},
            "annual_return_pct": round((math.exp(r_sharpe) - 1.0) * 100.0, 2),
            "annual_volatility_pct": round(v_sharpe * 100.0, 2),
            "sharpe_ratio": round(s_sharpe, 3),
        },
        "min_volatility": {
            "weights": {t: round(float(wt), 4) for t, wt in zip(tickers, w_minvol, strict=True)},
            "annual_return_pct": round((math.exp(r_minvol) - 1.0) * 100.0, 2),
            "annual_volatility_pct": round(v_minvol * 100.0, 2),
            "sharpe_ratio": round(s_minvol, 3),
        },
    }


def profile_cuda_monte_carlo(
    tickers: list[str],
    mean_daily_returns: np.ndarray,
    cov_daily: np.ndarray,
    *,
    n_paths: int = 50_000,
    horizon_days: int = TRADING_DAYS,
    precision: PrecisionType = "fp32",
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Run torch.profiler over a CUDA Monte Carlo call and return top operator breakdown."""
    try:
        import torch
        from torch.profiler import ProfilerActivity, profile
    except ImportError:
        return []

    if not torch.cuda.is_available():
        return []

    n_assets = len(tickers)
    mu = np.asarray(mean_daily_returns, dtype=np.float64).reshape(n_assets)
    cov = _regularize_cov(np.asarray(cov_daily, dtype=np.float64).reshape(n_assets, n_assets))
    chol = np.linalg.cholesky(cov)
    w = _normalize_weights(n_assets, None)

    # Warm-up run to exclude lazy CUDA context / cuBLAS initialization
    _simulate_torch(mu, chol, w, min(10_000, n_paths), horizon_days, 1, "cuda", precision)

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        _simulate_torch(mu, chol, w, n_paths, horizon_days, 42, "cuda", precision)

    events = prof.key_averages()
    rows: list[dict[str, Any]] = []
    for ev in events:
        cuda_us = getattr(ev, "self_device_time_total", 0.0) or getattr(ev, "self_cuda_time_total", 0.0)
        cpu_us = getattr(ev, "self_cpu_time_total", 0.0)
        if cuda_us <= 0 and cpu_us <= 0:
            continue
        rows.append(
            {
                "op": ev.key,
                "calls": int(ev.count),
                "cuda_ms": round(float(cuda_us) / 1000.0, 3),
                "cpu_ms": round(float(cpu_us) / 1000.0, 3),
            }
        )
    rows.sort(key=lambda r: r["cuda_ms"], reverse=True)
    return rows[:top_n]
