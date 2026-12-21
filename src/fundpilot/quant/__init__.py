"""Quantitative risk metrics, Student-t GARCH(1,1) CUDA Monte Carlo, attribution, & stress tests."""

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
    simulate_garch_t_mc,
    simulate_portfolio_mc,
)
from fundpilot.quant.risk_models import (
    GarchTParams,
    compute_risk_contributions,
    fit_garch_t_params,
    run_stress_tests,
    shrink_covariance,
)

__all__ = [
    "GarchTParams",
    "MonteCarloResult",
    "compute_asset_risk_metrics",
    "compute_correlation_matrix",
    "compute_log_returns",
    "compute_risk_contributions",
    "fetch_close_matrix",
    "fit_garch_t_params",
    "profile_cuda_monte_carlo",
    "run_stress_tests",
    "shrink_covariance",
    "simulate_efficient_frontier",
    "simulate_garch_t_mc",
    "simulate_portfolio_mc",
]
