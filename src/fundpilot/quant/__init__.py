"""Quantitative risk metrics, real return correlation, and CUDA Monte Carlo simulation."""

from __future__ import annotations

from fundpilot.quant.metrics import (
    compute_asset_risk_metrics,
    compute_correlation_matrix,
    compute_log_returns,
    fetch_close_matrix,
)
from fundpilot.quant.monte_carlo import (
    MonteCarloResult,
    profile_cuda_monte_carlo,
    simulate_efficient_frontier,
    simulate_portfolio_mc,
)

__all__ = [
    "MonteCarloResult",
    "compute_asset_risk_metrics",
    "compute_correlation_matrix",
    "compute_log_returns",
    "fetch_close_matrix",
    "profile_cuda_monte_carlo",
    "simulate_efficient_frontier",
    "simulate_portfolio_mc",
]
