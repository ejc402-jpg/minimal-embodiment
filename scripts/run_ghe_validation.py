"""Track 1 Controlled GHE Validation Suite (Paper Section 5.1).

Runs Monte Carlo validation sweeps against exact float64 ground truth g = a + B A^{-1} b
on two controlled environments:
  - `finite_mdp`: 2-phase discrete leader-follower MDP (exact enumeration)
  - `lqr`:        Continuous stochastic Gaussian LQR (exact Gauss-Hermite quadrature)

Sweeps implemented:
  (a) Damping delta & conditioning mu (Theorems 3, 5 & Corollary 7)
  (b) Pilot/eval split (m, n) at fixed N = m + n with fixed vs. shrinking delta ~ m^{-1/2}
      vs. undamped full-sample plug-in (Theorem 9 & Remark 2)
  (c) Residual weight rho in [0, 1] vs. closed-form oracle rho* (Theorem 8) and
      out-of-fold cross-fitted empirical rho_hat prototype (Deliverable 2)
  (d) Curvature ablation: (Fisher, Fisher) vs. (Fisher, Return-Hessian) vs.
      (Hessian, Return-Hessian) (Section 3.8 & Theorem 11)
  (e) Asymptotic normality & 95% CI coverage as n grows (Theorem 10):
      shrinking delta vs. fixed delta vs. Fisher-only pilot
  (f) Higher-N LQR curvature scaling slice (N in [1600, 6400, 25600]):
      (Fisher unscaled, Hessian eval) vs. (Fisher rescaled, Hessian eval) vs.
      (Hessian pilot, Hessian eval)
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from minimal_embodiment.ghe import (
    FiniteMDPConfig,
    FiniteTwoPhaseMDP,
    GroundTruth,
    LQRConfig,
    StochasticDesignLQR,
    cross_fitted_empirical_rho_ghe,
    cross_fitted_ghe,
    ghe_estimate,
    ghe_eval_influence_vectors,
    oracle_rho_and_mse,
    plugin_estimate,
)

# 95% chi-squared critical values for p = 1..4 (used for multivariate Wald coverage)
_CHI2_95: dict[int, float] = {
    1: 3.8414588,
    2: 5.9914645,
    3: 7.8147279,
    4: 9.4877290,
}


def _build_env(
    env_name: str,
    cond_scale: float,
    seed: int = 0,
) -> tuple[FiniteTwoPhaseMDP | StochasticDesignLQR, jax.Array, GroundTruth, float, float]:
    if env_name == "finite_mdp":
        env = FiniteTwoPhaseMDP(FiniteMDPConfig(num_designs=3, num_actions=4, cond_scale=cond_scale, seed=seed))
        phi = jnp.array([0.20, -0.25], dtype=jnp.float64)
        truth = env.ground_truth(phi)
        j_l, j_f = env.exact_objectives(phi, truth.theta)
        return env, phi, truth, float(j_l), float(j_f)
    if env_name == "lqr":
        env = StochasticDesignLQR(LQRConfig(horizon=3, cond_scale=cond_scale))
        phi = jnp.array([0.15, -0.10], dtype=jnp.float64)
        truth = env.ground_truth(phi)
        j_l, j_f = env.exact_objectives(phi, truth.theta)
        return env, phi, truth, float(j_l), float(j_f)
    raise ValueError(f"Unsupported env_name: {env_name}")


def _run_chunked_vmap(
    trial_fn: Callable[[jax.Array], Any],
    keys: jax.Array,
    chunk_size: int = 32,
) -> Any:
    """Execute jax.jit(jax.vmap(trial_fn)) in chunks to bound peak memory at large N."""
    compiled = jax.jit(jax.vmap(trial_fn))
    n_keys = int(keys.shape[0])
    chunks = [compiled(keys[i : i + chunk_size]) for i in range(0, n_keys, chunk_size)]
    return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *chunks)


def _summarize_estimates(estimates: np.ndarray, truth_g: np.ndarray) -> dict[str, float]:
    """Compute empirical bias norm, variance trace, MSE, and mean cosine similarity."""
    mean_est = np.mean(estimates, axis=0)
    bias_vec = mean_est - truth_g
    bias_sq = float(np.dot(bias_vec, bias_vec))
    diffs_mean = estimates - mean_est[None, :]
    var_trace = float(np.mean(np.sum(diffs_mean**2, axis=-1)))
    mse = float(np.mean(np.sum((estimates - truth_g[None, :]) ** 2, axis=-1)))

    g_norm = float(np.linalg.norm(truth_g))
    est_norms = np.linalg.norm(estimates, axis=-1)
    cos_vals = np.sum(estimates * truth_g[None, :], axis=-1) / np.maximum(est_norms * g_norm, 1e-12)
    return {
        "bias_norm": float(np.sqrt(bias_sq)),
        "bias_sq": bias_sq,
        "variance": var_trace,
        "mse": mse,
        "cosine": float(np.mean(cos_vals)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sweep_damping_and_conditioning(
    env_name: str,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sweep (a): Damping delta and conditioning mu (Theorems 3, 5 & Corollary 7)."""
    rows: list[dict[str, Any]] = []
    cond_scales = [1.0, 0.2]
    deltas = [0.02, 0.05, 0.15, 0.4, 1.0]
    m_pilot, n_eval = 400, 1200

    for c_idx, cond_scale in enumerate(cond_scales):
        env, phi, truth, base_l, base_f = _build_env(env_name, cond_scale=cond_scale, seed=seed)
        truth_g = np.asarray(truth.g, dtype=np.float64)

        for d_idx, delta in enumerate(deltas):
            key = jax.random.key(seed * 1000 + c_idx * 100 + d_idx)
            keys = jax.random.split(key, trials)

            def one_trial(
                k: jax.Array,
                env_obj: FiniteTwoPhaseMDP | StochasticDesignLQR = env,
                phi_val: jax.Array = phi,
                theta_val: jax.Array = truth.theta,
                d_val: float = delta,
                bl: float = base_l,
                bf: float = base_f,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                batch = env_obj.sample_trajectories(k, phi_val, theta_val, m_pilot + n_eval)
                p_b = batch.slice(0, m_pilot)
                e_b = batch.slice(m_pilot, m_pilot + n_eval)
                r0 = ghe_estimate(
                    p_b, e_b, rho=0.0, delta=d_val, pilot_mode="fisher", eval_mode="hessian",
                    rescale_pilot=True, baseline_l=bl, baseline_f=bf,
                )
                r1 = ghe_estimate(
                    p_b, e_b, rho=1.0, delta=d_val, pilot_mode="fisher", eval_mode="hessian",
                    rescale_pilot=True, baseline_l=bl, baseline_f=bf,
                )
                rcf = cross_fitted_ghe(
                    batch, rho=1.0, delta=d_val, pilot_mode="fisher", eval_mode="hessian",
                    rescale_pilot=True, baseline_l=bl, baseline_f=bf,
                )
                return r0.g_hat, r1.g_hat, rcf.g_hat

            g0, g1, gcf = _run_chunked_vmap(one_trial, keys)
            for label, arr in (("ghe_rho0", g0), ("ghe_rho1", g1), ("ghe_cf_rho1", gcf)):
                stats = _summarize_estimates(np.asarray(arr), truth_g)
                rows.append(
                    {
                        "env": env_name,
                        "cond_scale": cond_scale,
                        "mu": truth.mu,
                        "cond_num": truth.condition_number,
                        "delta": delta,
                        "method": label,
                        **stats,
                    }
                )
    return rows


def sweep_split_and_shrinking_delta(
    env_name: str,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sweep (b): Pilot/eval split (m, n) at fixed N = m + n with fixed vs. shrinking delta."""
    rows: list[dict[str, Any]] = []
    env, phi, truth, base_l, base_f = _build_env(env_name, cond_scale=0.4, seed=seed)
    truth_g = np.asarray(truth.g, dtype=np.float64)

    n_total = 1600
    pilot_fracs = [0.05, 0.10, 0.20, 0.35, 0.50, 0.70]
    fixed_delta = 0.40
    shrink_coeff = 3.0

    base_keys = jax.random.split(jax.random.key(seed * 2000 + 99), trials)

    def plugin_trial(k: jax.Array) -> jax.Array:
        batch = env.sample_trajectories(k, phi, truth.theta, n_total)
        return plugin_estimate(batch, delta=0.0, curvature_mode="hessian", baseline_l=base_l, baseline_f=base_f)

    plug_arr = np.asarray(_run_chunked_vmap(plugin_trial, base_keys))
    plug_stats = _summarize_estimates(plug_arr, truth_g)
    rows.append(
        {
            "env": env_name,
            "n_total": n_total,
            "m_pilot": n_total,
            "n_eval": n_total,
            "pilot_frac": 1.0,
            "delta": 0.0,
            "method": "plugin_undamped",
            **plug_stats,
        }
    )

    for f_idx, frac in enumerate(pilot_fracs):
        m_pilot = round(frac * n_total)
        n_eval = n_total - m_pilot
        shrink_delta = shrink_coeff / np.sqrt(m_pilot)
        keys = jax.random.split(jax.random.key(seed * 2000 + f_idx), trials)

        def split_trial(
            k: jax.Array,
            m_p: int = m_pilot,
            d_sh: float = shrink_delta,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            batch = env.sample_trajectories(k, phi, truth.theta, n_total)
            p_b = batch.slice(0, m_p)
            e_b = batch.slice(m_p, n_total)
            g_fixed = ghe_estimate(
                p_b, e_b, rho=1.0, delta=fixed_delta, pilot_mode="fisher", eval_mode="hessian",
                rescale_pilot=True, baseline_l=base_l, baseline_f=base_f,
            ).g_hat
            g_shrink = ghe_estimate(
                p_b, e_b, rho=1.0, delta=d_sh, pilot_mode="fisher", eval_mode="hessian",
                rescale_pilot=True, baseline_l=base_l, baseline_f=base_f,
            ).g_hat
            g_rho0 = ghe_estimate(
                p_b, e_b, rho=0.0, delta=d_sh, pilot_mode="fisher", eval_mode="hessian",
                rescale_pilot=True, baseline_l=base_l, baseline_f=base_f,
            ).g_hat
            return g_fixed, g_shrink, g_rho0

        gf, gs, g0 = _run_chunked_vmap(split_trial, keys)
        for label, d_val, arr in (
            ("ghe_rho1_fixed_delta", fixed_delta, gf),
            ("ghe_rho1_shrinking_delta", shrink_delta, gs),
            ("ghe_rho0_shrinking_delta", shrink_delta, g0),
        ):
            stats = _summarize_estimates(np.asarray(arr), truth_g)
            rows.append(
                {
                    "env": env_name,
                    "n_total": n_total,
                    "m_pilot": m_pilot,
                    "n_eval": n_eval,
                    "pilot_frac": frac,
                    "delta": d_val,
                    "method": label,
                    **stats,
                }
            )
    return rows


def sweep_rho_and_oracle(
    env_name: str,
    trials: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Sweep (c): rho in [0, 1] vs. Theorem 8 oracle rho* and empirical cross-fitted rho_hat."""
    rows: list[dict[str, Any]] = []
    env, phi, truth, base_l, base_f = _build_env(env_name, cond_scale=0.35, seed=seed)
    truth_g = np.asarray(truth.g, dtype=np.float64)

    m_pilot, n_eval = 400, 800
    delta = 0.35
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    large_eval = env.sample_trajectories(jax.random.key(seed * 3000 + 777), phi, truth.theta, 20_000)
    oracle_rhos: list[float] = []
    oracle_mses: list[float] = []
    for p_idx in range(16):
        p_sample = env.sample_trajectories(jax.random.key(seed * 3000 + 500 + p_idx), phi, truth.theta, m_pilot)
        r_star, mse_star, _ = oracle_rho_and_mse(
            truth=truth,
            pilot=p_sample,
            large_eval_sample=large_eval,
            n_eval=n_eval,
            delta=delta,
            pilot_mode="fisher",
            eval_mode="hessian",
            rescale_pilot=True,
            baseline_l=base_l,
            baseline_f=base_f,
        )
        oracle_rhos.append(r_star)
        oracle_mses.append(mse_star)

    keys = jax.random.split(jax.random.key(seed * 3000 + 1), trials)

    for rho in rhos:
        def rho_trial(k: jax.Array, r_val: float = rho) -> jax.Array:
            batch = env.sample_trajectories(k, phi, truth.theta, m_pilot + n_eval)
            return ghe_estimate(
                batch.slice(0, m_pilot),
                batch.slice(m_pilot, m_pilot + n_eval),
                rho=r_val,
                delta=delta,
                pilot_mode="fisher",
                eval_mode="hessian",
                rescale_pilot=True,
                baseline_l=base_l,
                baseline_f=base_f,
            ).g_hat

        est = np.asarray(_run_chunked_vmap(rho_trial, keys))
        stats = _summarize_estimates(est, truth_g)
        rows.append({"env": env_name, "rho": rho, "method": "fixed_rho", **stats})

    def emp_trial(k: jax.Array) -> tuple[jax.Array, jax.Array]:
        batch = env.sample_trajectories(k, phi, truth.theta, m_pilot + n_eval)
        return cross_fitted_empirical_rho_ghe(
            batch,
            delta=delta,
            pilot_mode="fisher",
            eval_mode="hessian",
            rescale_pilot=True,
            baseline_l=base_l,
            baseline_f=base_f,
        )

    emp_g, emp_rhos = _run_chunked_vmap(emp_trial, keys)
    emp_stats = _summarize_estimates(np.asarray(emp_g), truth_g)
    mean_emp_rho = float(jnp.mean(emp_rhos))
    rows.append({"env": env_name, "rho": mean_emp_rho, "method": "cross_fitted_empirical_rho", **emp_stats})

    oracle_summary = {
        "oracle_rho_mean": float(np.mean(oracle_rhos)),
        "oracle_mse_mean": float(np.mean(oracle_mses)),
        "empirical_rho_mean": mean_emp_rho,
        "empirical_mse": emp_stats["mse"],
    }
    return rows, oracle_summary


def sweep_curvature_ablation(
    env_name: str,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sweep (d): Curvature ablation (Section 3.8 & Theorem 11)."""
    rows: list[dict[str, Any]] = []
    env, phi, truth, base_l, base_f = _build_env(env_name, cond_scale=0.35, seed=seed)
    truth_g = np.asarray(truth.g, dtype=np.float64)

    m_pilot, n_eval = 250, 1000
    delta = 0.15
    keys = jax.random.split(jax.random.key(seed * 4000 + 1), trials)

    configs: list[tuple[str, str, str, bool]] = [
        ("fisher_pilot__fisher_eval", "fisher", "fisher", False),
        ("fisher_unscaled__hessian_eval", "fisher", "hessian", False),
        ("fisher_rescaled__hessian_eval", "fisher", "hessian", True),
        ("hessian_pilot__hessian_eval", "hessian", "hessian", False),
    ]

    for label, p_mode, e_mode, rescale in configs:
        def curv_trial(
            k: jax.Array,
            pm: str = p_mode,
            em: str = e_mode,
            rs: bool = rescale,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            batch = env.sample_trajectories(k, phi, truth.theta, m_pilot + n_eval)
            res = ghe_estimate(
                batch.slice(0, m_pilot),
                batch.slice(m_pilot, m_pilot + n_eval),
                rho=1.0,
                delta=delta,
                pilot_mode=pm,  # type: ignore[arg-type]
                eval_mode=em,  # type: ignore[arg-type]
                rescale_pilot=rs,
                guardrail_ratio=5.0,
                baseline_l=base_l,
                baseline_f=base_f,
            )
            return res.g_hat, res.cg_indefinite, res.guardrail_triggered

        est, indef, guard = _run_chunked_vmap(curv_trial, keys)
        stats = _summarize_estimates(np.asarray(est), truth_g)
        rows.append(
            {
                "env": env_name,
                "config": label,
                "pilot_mode": p_mode,
                "eval_mode": e_mode,
                "rescale_pilot": rescale,
                "indefinite_rate": float(jnp.mean(indef)),
                "guardrail_rate": float(jnp.mean(guard)),
                **stats,
            }
        )
    return rows


def sweep_asymptotic_normality(
    env_name: str,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sweep (e): Theorem 10 Asymptotic Normality & 95% CI coverage as n grows.

    Compares shrinking damping delta ~ m^{-1/2} (vanishing pilot bias) against
    fixed damping and Fisher-only pilot (non-vanishing pilot bias), plus rho=0.
    Uses m = round(6 * n^0.65) so m >> sqrt(n) and sqrt(n) * delta^2 -> 0 at rho=1.
    """
    rows: list[dict[str, Any]] = []
    cond_scale = 0.6 if env_name == "finite_mdp" else 1.0
    env, phi, truth, base_l, base_f = _build_env(env_name, cond_scale=cond_scale, seed=seed)
    truth_g = np.asarray(truth.g, dtype=np.float64)
    p_dim = int(truth_g.shape[0])
    chi2_crit = _CHI2_95[p_dim]

    n_grid = [400, 1600, 6400, 25600] if env_name == "finite_mdp" else [800, 3200, 12800]
    fixed_delta = 0.45 if env_name == "finite_mdp" else 1.5
    shrink_coeff = 1.5 if env_name == "finite_mdp" else 2.5

    for n_idx, n_eval in enumerate(n_grid):
        m_pilot = round(6.0 * (n_eval**0.65))
        shrink_delta = shrink_coeff / np.sqrt(m_pilot)
        keys = jax.random.split(jax.random.key(seed * 5000 + n_idx), trials)
        chunk = 16 if (m_pilot + n_eval) >= 12000 else 32

        methods: list[tuple[str, float, float, str]] = [
            ("hessian_shrinking_rho1", 1.0, shrink_delta, "hessian"),
            ("hessian_shrinking_rho0", 0.0, shrink_delta, "hessian"),
            ("hessian_fixed_delta_rho1", 1.0, fixed_delta, "hessian"),
            ("fisher_pilot_rho1", 1.0, shrink_delta, "fisher"),
        ]

        for label, rho_val, d_val, p_mode in methods:
            def norm_trial(
                k: jax.Array,
                m_p: int = m_pilot,
                n_e: int = n_eval,
                r_v: float = rho_val,
                d_v: float = d_val,
                pm: str = p_mode,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                batch = env.sample_trajectories(k, phi, truth.theta, m_p + n_e)
                return ghe_eval_influence_vectors(
                    pilot=batch.slice(0, m_p),
                    eval_batch=batch.slice(m_p, m_p + n_e),
                    rho=r_v,
                    delta=d_v,
                    pilot_mode=pm,  # type: ignore[arg-type]
                    eval_mode="hessian",
                    rescale_pilot=False,
                    baseline_l=base_l,
                    baseline_f=base_f,
                )

            g_hats, cov_means, indefs = _run_chunked_vmap(norm_trial, keys, chunk_size=chunk)
            g_np = np.asarray(g_hats, dtype=np.float64)
            cov_np = np.asarray(cov_means, dtype=np.float64)
            stats = _summarize_estimates(g_np, truth_g)

            # Coordinatewise 95% CI coverage and standardized |z|-score
            se = np.sqrt(np.maximum(np.diagonal(cov_np, axis1=1, axis2=2), 1e-18))
            abs_z = np.abs(g_np - truth_g[None, :]) / se
            coord_cov = float(np.mean(abs_z <= 1.95996398454))
            mean_abs_z = float(np.mean(abs_z))

            # Joint multivariate Wald 95% confidence-ellipse coverage
            wald_covered = 0
            for t in range(trials):
                diff = g_np[t] - truth_g
                cov_t = cov_np[t] + 1e-12 * np.eye(p_dim)
                stat = float(diff @ np.linalg.solve(cov_t, diff))
                if stat <= chi2_crit:
                    wald_covered += 1
            wald_cov = wald_covered / trials

            rows.append(
                {
                    "env": env_name,
                    "n_eval": n_eval,
                    "m_pilot": m_pilot,
                    "delta": d_val,
                    "method": label,
                    "coord_ci95_coverage": coord_cov,
                    "wald_ci95_coverage": wald_cov,
                    "mean_abs_z": mean_abs_z,
                    "indefinite_rate": float(jnp.mean(indefs)),
                    **stats,
                }
            )
    return rows


def sweep_high_n_lqr_curvature(
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Higher-N LQR slice (N in [1600, 6400, 25600]): unscaled vs. rescaled Fisher vs. Hessian."""
    rows: list[dict[str, Any]] = []
    env, phi, truth, base_l, base_f = _build_env("lqr", cond_scale=0.35, seed=seed)
    truth_g = np.asarray(truth.g, dtype=np.float64)

    n_totals = [1600, 6400, 25600]
    configs: list[tuple[str, str, str, bool]] = [
        ("fisher_unscaled__hessian_eval", "fisher", "hessian", False),
        ("fisher_rescaled__hessian_eval", "fisher", "hessian", True),
        ("hessian_pilot__hessian_eval", "hessian", "hessian", False),
    ]

    for n_idx, n_total in enumerate(n_totals):
        m_pilot = n_total // 4
        n_eval = n_total - m_pilot
        delta = 3.0 / np.sqrt(m_pilot)
        keys = jax.random.split(jax.random.key(seed * 6000 + n_idx), trials)
        chunk = 8 if n_total >= 25600 else (16 if n_total >= 6400 else 32)

        for label, p_mode, e_mode, rescale in configs:
            def high_n_trial(
                k: jax.Array,
                m_p: int = m_pilot,
                n_t: int = n_total,
                d_v: float = delta,
                pm: str = p_mode,
                em: str = e_mode,
                rs: bool = rescale,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                batch = env.sample_trajectories(k, phi, truth.theta, n_t)
                res = ghe_estimate(
                    batch.slice(0, m_p),
                    batch.slice(m_p, n_t),
                    rho=1.0,
                    delta=d_v,
                    pilot_mode=pm,  # type: ignore[arg-type]
                    eval_mode=em,  # type: ignore[arg-type]
                    rescale_pilot=rs,
                    guardrail_ratio=5.0,
                    baseline_l=base_l,
                    baseline_f=base_f,
                )
                return res.g_hat, res.cg_indefinite, res.guardrail_triggered, res.pilot_scale

            est, indef, guard, p_scales = _run_chunked_vmap(high_n_trial, keys, chunk_size=chunk)
            stats = _summarize_estimates(np.asarray(est), truth_g)
            rows.append(
                {
                    "env": "lqr",
                    "n_total": n_total,
                    "m_pilot": m_pilot,
                    "n_eval": n_eval,
                    "delta": delta,
                    "config": label,
                    "mean_pilot_scale": float(jnp.mean(p_scales)),
                    "indefinite_rate": float(jnp.mean(indef)),
                    "guardrail_rate": float(jnp.mean(guard)),
                    **stats,
                }
            )
    return rows


def _plot_summary(
    env_name: str,
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    rows_c: list[dict[str, Any]],
    oracle_c: dict[str, float],
    rows_d: list[dict[str, Any]],
    rows_e: list[dict[str, Any]],
    rows_high_n: list[dict[str, Any]] | None,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=150)

    # Panel (a): Bias norm vs delta
    ax = axes[0, 0]
    for cond_scale, ls in ((1.0, "-"), (0.2, "--")):
        for method, color, lbl in (
            ("ghe_rho0", "#1f77b4", "rho=0"),
            ("ghe_rho1", "#d62728", "rho=1"),
        ):
            sub = [r for r in rows_a if r["cond_scale"] == cond_scale and r["method"] == method]
            sub.sort(key=lambda r: r["delta"])
            ax.plot(
                [r["delta"] for r in sub],
                [r["bias_norm"] for r in sub],
                marker="o",
                linestyle=ls,
                color=color,
                label=f"{lbl} (cond={cond_scale})",
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("(a) Bias Norm vs. Damping delta & Conditioning")
    ax.set_xlabel("Damping delta")
    ax.set_ylabel("||E[g_hat] - g||_2")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (b): MSE vs pilot fraction m/N
    ax = axes[0, 1]
    for method, color, lbl in (
        ("ghe_rho0_shrinking_delta", "#1f77b4", "GHE rho=0 (delta~m^-1/2)"),
        ("ghe_rho1_fixed_delta", "#ff7f0e", "GHE rho=1 (fixed delta)"),
        ("ghe_rho1_shrinking_delta", "#d62728", "GHE rho=1 (delta~m^-1/2)"),
    ):
        sub = [r for r in rows_b if r["method"] == method]
        sub.sort(key=lambda r: r["pilot_frac"])
        ax.plot([r["pilot_frac"] for r in sub], [r["mse"] for r in sub], marker="o", color=color, label=lbl)
    plug = [r for r in rows_b if r["method"] == "plugin_undamped"]
    if plug:
        ax.axhline(plug[0]["mse"], color="#555555", linestyle=":", label="Undamped Plug-in (Rem. 2)")
    ax.set_yscale("log")
    ax.set_title("(b) MSE vs. Pilot Fraction m/N (Fixed N)")
    ax.set_xlabel("Pilot fraction m / N")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (c): MSE vs rho + Oracle rho* + Empirical rho_hat
    ax = axes[0, 2]
    fixed_c = [r for r in rows_c if r["method"] == "fixed_rho"]
    fixed_c.sort(key=lambda r: r["rho"])
    ax.plot([r["rho"] for r in fixed_c], [r["mse"] for r in fixed_c], marker="o", color="#2ca02c", label="Split GHE MSE(rho)")
    ax.axvline(oracle_c["oracle_rho_mean"], color="#9467bd", linestyle="--", label=f"Oracle rho*={oracle_c['oracle_rho_mean']:.2f}")
    ax.scatter(
        [oracle_c["empirical_rho_mean"]],
        [oracle_c["empirical_mse"]],
        color="#d62728",
        s=70,
        zorder=5,
        label=f"Cross-fit emp rho={oracle_c['empirical_rho_mean']:.2f}",
    )
    ax.set_title("(c) Bias-Variance Trade-off Across rho")
    ax.set_xlabel("Residual weight rho")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (d): Curvature ablation bar chart
    ax = axes[1, 0]
    labels = [r["config"].replace("__", "\n") for r in rows_d]
    x = np.arange(len(labels))
    bias_sq = [r["bias_sq"] for r in rows_d]
    var_vals = [r["variance"] for r in rows_d]
    ax.bar(x, bias_sq, label="Bias^2", color="#1f77b4")
    ax.bar(x, var_vals, bottom=bias_sq, label="Variance", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_title("(d) Curvature Ablation (Sec. 3.8 / Thm. 11)")
    ax.set_ylabel("MSE = Bias^2 + Variance")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (e): Theorem 10 Asymptotic Normality & 95% CI coverage
    ax = axes[1, 1]
    for method, color, lbl in (
        ("hessian_shrinking_rho1", "#2ca02c", "Hessian shrink delta (rho=1)"),
        ("hessian_shrinking_rho0", "#1f77b4", "Hessian shrink delta (rho=0)"),
        ("hessian_fixed_delta_rho1", "#ff7f0e", "Hessian fixed delta (rho=1)"),
        ("fisher_pilot_rho1", "#d62728", "Fisher pilot (rho=1)"),
    ):
        sub = [r for r in rows_e if r["method"] == method]
        sub.sort(key=lambda r: r["n_eval"])
        ax.plot(
            [r["n_eval"] for r in sub],
            [100.0 * r["coord_ci95_coverage"] for r in sub],
            marker="o",
            color=color,
            label=lbl,
        )
    ax.axhline(95.0, color="#222222", linestyle=":", label="Nominal 95%")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 105.0)
    ax.set_title("(e) 95% CI Coverage vs. n (Theorem 10)")
    ax.set_xlabel("Eval sample size n")
    ax.set_ylabel("95% CI Coverage (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel (f): Higher-N LQR curvature slice (or Wald CI coverage on finite_mdp)
    ax = axes[1, 2]
    if rows_high_n:
        for cfg_name, color, lbl in (
            ("fisher_unscaled__hessian_eval", "#1f77b4", "Fisher unscaled + Hess eval"),
            ("fisher_rescaled__hessian_eval", "#2ca02c", "Fisher rescaled + Hess eval"),
            ("hessian_pilot__hessian_eval", "#d62728", "Hessian pilot + Hess eval"),
        ):
            sub = [r for r in rows_high_n if r["config"] == cfg_name]
            sub.sort(key=lambda r: r["n_total"])
            ax.plot(
                [r["n_total"] for r in sub],
                [r["mse"] for r in sub],
                marker="o",
                color=color,
                label=lbl,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("(f) High-N LQR Scaling: Rescaled vs. Unscaled")
        ax.set_xlabel("Total trajectories N = m + n")
        ax.set_ylabel("MSE")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    else:
        for method, color, lbl in (
            ("hessian_shrinking_rho1", "#2ca02c", "Hessian shrink delta (rho=1)"),
            ("hessian_shrinking_rho0", "#1f77b4", "Hessian shrink delta (rho=0)"),
            ("hessian_fixed_delta_rho1", "#ff7f0e", "Hessian fixed delta (rho=1)"),
            ("fisher_pilot_rho1", "#d62728", "Fisher pilot (rho=1)"),
        ):
            sub = [r for r in rows_e if r["method"] == method]
            sub.sort(key=lambda r: r["n_eval"])
            ax.plot(
                [r["n_eval"] for r in sub],
                [100.0 * r["wald_ci95_coverage"] for r in sub],
                marker="s",
                color=color,
                label=lbl,
            )
        ax.axhline(95.0, color="#222222", linestyle=":", label="Nominal 95%")
        ax.set_xscale("log")
        ax.set_ylim(0.0, 105.0)
        ax.set_title("(f) Joint Wald 95% Ellipse Coverage (Thm. 10)")
        ax.set_xlabel("Eval sample size n")
        ax.set_ylabel("Wald 95% Coverage (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.suptitle(f"Track 1 GHE Controlled Validation — {env_name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_for_env(env_name: str, trials: int, seed: int, output_dir: Path) -> None:
    print(f"\n================ Track 1 Validation: {env_name} (trials={trials}) ================")
    rows_a = sweep_damping_and_conditioning(env_name, trials=trials, seed=seed)
    rows_b = sweep_split_and_shrinking_delta(env_name, trials=trials, seed=seed)
    rows_c, oracle_c = sweep_rho_and_oracle(env_name, trials=trials, seed=seed)
    rows_d = sweep_curvature_ablation(env_name, trials=trials, seed=seed)
    rows_e = sweep_asymptotic_normality(env_name, trials=trials, seed=seed)
    rows_high_n = sweep_high_n_lqr_curvature(trials=trials, seed=seed) if env_name == "lqr" else None

    _write_csv(output_dir / f"ghe_{env_name}_sweep_a_damping.csv", rows_a)
    _write_csv(output_dir / f"ghe_{env_name}_sweep_b_split.csv", rows_b)
    _write_csv(output_dir / f"ghe_{env_name}_sweep_c_rho.csv", rows_c)
    _write_csv(output_dir / f"ghe_{env_name}_sweep_d_curvature.csv", rows_d)
    _write_csv(output_dir / f"ghe_{env_name}_sweep_e_normality.csv", rows_e)
    if rows_high_n is not None:
        _write_csv(output_dir / "ghe_lqr_high_n_curvature.csv", rows_high_n)

    plot_path = output_dir / f"ghe_validation_{env_name}.png"
    _plot_summary(env_name, rows_a, rows_b, rows_c, oracle_c, rows_d, rows_e, rows_high_n, plot_path)

    print("\n--- (a) Damping delta & conditioning (selected delta=0.4) ---")
    for r in rows_a:
        if r["delta"] == 0.4:
            print(
                f"  cond={r['cond_scale']:<4} mu={r['mu']:.4f} {r['method']:<12} | "
                f"bias={r['bias_norm']:.4f} var={r['variance']:.4f} mse={r['mse']:.4f} cos={r['cosine']:.4f}"
            )

    print("\n--- (b) Pilot/eval split m/N (fixed N=1600) ---")
    for r in rows_b:
        if r["method"] in ("plugin_undamped", "ghe_rho1_shrinking_delta", "ghe_rho0_shrinking_delta"):
            print(
                f"  frac={r['pilot_frac']:<4.2f} delta={r['delta']:.3f} {r['method']:<24} | "
                f"bias={r['bias_norm']:.4f} var={r['variance']:.4f} mse={r['mse']:.4f} cos={r['cosine']:.4f}"
            )

    print("\n--- (c) rho sweep vs. Oracle rho* & empirical cross-fit rho_hat ---")
    for r in rows_c:
        print(
            f"  {r['method']:<26} rho={r['rho']:.3f} | "
            f"bias={r['bias_norm']:.4f} var={r['variance']:.4f} mse={r['mse']:.4f} cos={r['cosine']:.4f}"
        )
    print(
        f"  Oracle (Thm. 8): mean rho*={oracle_c['oracle_rho_mean']:.3f}, "
        f"mean oracle MSE={oracle_c['oracle_mse_mean']:.4f}"
    )

    print("\n--- (d) Curvature ablation (Sec. 3.8 / Theorem 11) ---")
    for r in rows_d:
        print(
            f"  {r['config']:<32} | bias={r['bias_norm']:.4f} var={r['variance']:.4f} "
            f"mse={r['mse']:.4f} cos={r['cosine']:.4f} indef={r['indefinite_rate']:.2%} guard={r['guardrail_rate']:.2%}"
        )

    print("\n--- (e) Asymptotic Normality & 95% CI Coverage (Theorem 10) ---")
    for r in rows_e:
        print(
            f"  n={r['n_eval']:<5} m={r['m_pilot']:<4} {r['method']:<24} | "
            f"coord95={r['coord_ci95_coverage']:.1%} wald95={r['wald_ci95_coverage']:.1%} "
            f"|z|={r['mean_abs_z']:.2f} bias={r['bias_norm']:.4f} indef={r['indefinite_rate']:.1%}"
        )

    if rows_high_n is not None:
        print("\n--- (f) High-N LQR Curvature Scaling (N in [1600, 6400, 25600]) ---")
        for r in rows_high_n:
            print(
                f"  N={r['n_total']:<5} m={r['m_pilot']:<4} {r['config']:<30} | "
                f"bias={r['bias_norm']:.4f} var={r['variance']:.4f} mse={r['mse']:.4f} "
                f"cos={r['cosine']:.4f} gamma={r['mean_pilot_scale']:.2f} "
                f"indef={r['indefinite_rate']:.1%} guard={r['guardrail_rate']:.1%}"
            )

    print(f"\nSaved summary figure -> {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paper Sec. 5.1 GHE Controlled Validation.")
    parser.add_argument("--env", choices=["finite_mdp", "lqr", "both"], default="both")
    parser.add_argument("--trials", type=int, default=128, help="Monte Carlo trials per point.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    envs = ["finite_mdp", "lqr"] if args.env == "both" else [args.env]
    for env_name in envs:
        run_for_env(env_name, trials=args.trials, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
