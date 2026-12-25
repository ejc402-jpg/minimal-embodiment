"""Generalized Hypergradient Estimation (GHE) for Stackelberg Policy Optimization.

Track 1 controlled validation suite (Paper Section 5.1):
- Exact-ground-truth 2-phase finite MDP (`finite_mdp`)
- Exact-ground-truth stochastic Gaussian LQR (`lqr`)
- Proposition 2 score estimators, matrix-free Algorithm 1 GHE, cross-fitting,
  and theoretical bias/variance/oracle-rho diagnostics (`estimators`)
"""

from minimal_embodiment.ghe.estimators import (
    BatchStats,
    GHEResult,
    GroundTruth,
    TrajectoryScores,
    cg_solve,
    compute_batch_stats,
    cross_fitted_empirical_rho_ghe,
    cross_fitted_ghe,
    ghe_estimate,
    ghe_eval_influence_vectors,
    oracle_rho_and_mse,
    plugin_estimate,
    spectral_filter_value,
    theoretical_conditional_bias,
)
from minimal_embodiment.ghe.finite_mdp import FiniteMDPConfig, FiniteTwoPhaseMDP
from minimal_embodiment.ghe.lqr import LQRConfig, StochasticDesignLQR

__all__ = [
    "BatchStats",
    "FiniteMDPConfig",
    "FiniteTwoPhaseMDP",
    "GHEResult",
    "GroundTruth",
    "LQRConfig",
    "StochasticDesignLQR",
    "TrajectoryScores",
    "cg_solve",
    "compute_batch_stats",
    "cross_fitted_empirical_rho_ghe",
    "cross_fitted_ghe",
    "ghe_estimate",
    "ghe_eval_influence_vectors",
    "oracle_rho_and_mse",
    "plugin_estimate",
    "spectral_filter_value",
    "theoretical_conditional_bias",
]
