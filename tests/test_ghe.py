"""Unit tests for Track 1 Generalized Hypergradient Estimation (GHE) benchmarks and estimators."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from minimal_embodiment.ghe import (
    FiniteMDPConfig,
    FiniteTwoPhaseMDP,
    LQRConfig,
    StochasticDesignLQR,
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


def _numerical_bilevel_grad(env: FiniteTwoPhaseMDP | StochasticDesignLQR, phi: jax.Array, eps: float = 1e-5) -> np.ndarray:
    """Central finite-difference gradient of F(phi) = J_L(phi, theta*(phi))."""
    phi_np = np.asarray(phi, dtype=np.float64)
    grad = np.zeros_like(phi_np)
    for i in range(phi_np.size):
        e_i = np.zeros_like(phi_np)
        e_i[i] = eps
        p_plus = jnp.asarray(phi_np + e_i, dtype=jnp.float64)
        p_minus = jnp.asarray(phi_np - e_i, dtype=jnp.float64)
        th_plus = env.solve_follower_optimum(p_plus)
        th_minus = env.solve_follower_optimum(p_minus)
        f_plus = float(env.exact_objectives(p_plus, th_plus)[0])
        f_minus = float(env.exact_objectives(p_minus, th_minus)[0])
        grad[i] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def test_finite_mdp_exact_ground_truth_and_non_zero_b() -> None:
    env = FiniteTwoPhaseMDP(FiniteMDPConfig(num_designs=3, num_actions=4, cond_scale=0.5, seed=0))
    phi = jnp.array([0.2, -0.3], dtype=jnp.float64)
    truth = env.ground_truth(phi)

    # Follower optimality: grad_theta J_F(phi, theta*) == 0
    grad_jf = jax.grad(lambda th: env.exact_objectives(phi, th)[1])(truth.theta)
    assert float(jnp.linalg.norm(grad_jf)) < 1e-10
    assert truth.mu > 0.0
    # Remark 1: misaligned leader/follower returns guarantee b != 0 at theta*
    assert float(jnp.linalg.norm(truth.b)) > 1e-2

    # Implicit hypergradient g = a + B A^{-1} b matches finite diff of F(phi)
    fd_g = _numerical_bilevel_grad(env, phi)
    np.testing.assert_allclose(np.asarray(truth.g), fd_g, rtol=1e-5, atol=1e-6)


def test_lqr_exact_ground_truth_and_non_zero_b() -> None:
    env = StochasticDesignLQR(LQRConfig(horizon=3, cond_scale=0.6))
    phi = jnp.array([0.15, -0.10], dtype=jnp.float64)
    truth = env.ground_truth(phi)

    grad_jf = jax.grad(lambda th: env.exact_objectives(phi, th)[1])(truth.theta)
    assert float(jnp.linalg.norm(grad_jf)) < 1e-10
    assert truth.mu > 0.0
    assert float(jnp.linalg.norm(truth.b)) > 1e-2

    fd_g = _numerical_bilevel_grad(env, phi)
    np.testing.assert_allclose(np.asarray(truth.g), fd_g, rtol=1e-5, atol=1e-6)


def test_proposition2_score_unbiasedness_finite_mdp_and_lqr() -> None:
    # 1. Finite MDP
    mdp = FiniteTwoPhaseMDP(FiniteMDPConfig(num_designs=3, num_actions=4, cond_scale=1.0, seed=1))
    phi_mdp = jnp.array([0.1, -0.2], dtype=jnp.float64)
    truth_mdp = mdp.ground_truth(phi_mdp)
    batch_mdp = mdp.sample_trajectories(jax.random.key(11), phi_mdp, truth_mdp.theta, num_trajectories=50_000)
    stats_mdp = compute_batch_stats(batch_mdp)
    # Also verify unbiasedness with constant reward baseline subtraction
    stats_mdp_base = compute_batch_stats(batch_mdp, baseline_l=0.5, baseline_f=0.5)

    for st in (stats_mdp, stats_mdp_base):
        np.testing.assert_allclose(np.asarray(st.a_hat), np.asarray(truth_mdp.a), atol=0.04)
        np.testing.assert_allclose(np.asarray(st.b_hat), np.asarray(truth_mdp.b), atol=0.04)
        np.testing.assert_allclose(np.asarray(st.B_hat), np.asarray(truth_mdp.B), atol=0.06)
        np.testing.assert_allclose(np.asarray(st.A_hat), np.asarray(truth_mdp.A), atol=0.08)
        np.testing.assert_allclose(np.asarray(st.F_hat), np.asarray(truth_mdp.fisher), atol=0.03)

    # 2. Stochastic Design LQR
    lqr = StochasticDesignLQR(LQRConfig(horizon=3, cond_scale=1.0))
    phi_lqr = jnp.array([0.1, -0.1], dtype=jnp.float64)
    truth_lqr = lqr.ground_truth(phi_lqr)
    batch_lqr = lqr.sample_trajectories(jax.random.key(22), phi_lqr, truth_lqr.theta, num_trajectories=60_000)
    j_l_exact, j_f_exact = lqr.exact_objectives(phi_lqr, truth_lqr.theta)
    stats_lqr = compute_batch_stats(batch_lqr, baseline_l=float(j_l_exact), baseline_f=float(j_f_exact))

    np.testing.assert_allclose(np.asarray(stats_lqr.a_hat), np.asarray(truth_lqr.a), atol=0.15)
    np.testing.assert_allclose(np.asarray(stats_lqr.b_hat), np.asarray(truth_lqr.b), atol=0.15)
    np.testing.assert_allclose(np.asarray(stats_lqr.B_hat), np.asarray(truth_lqr.B), atol=0.25)
    np.testing.assert_allclose(np.asarray(stats_lqr.A_hat), np.asarray(truth_lqr.A), atol=0.35)
    np.testing.assert_allclose(np.asarray(stats_lqr.F_hat), np.asarray(truth_lqr.fisher), atol=0.20)


def test_theorem3_exact_conditional_bias_and_double_robustness() -> None:
    mdp = FiniteTwoPhaseMDP(FiniteMDPConfig(seed=3))
    phi = jnp.array([0.25, -0.15], dtype=jnp.float64)
    truth = mdp.ground_truth(phi)

    w_star = jnp.linalg.solve(truth.A, truth.B.T).T
    u_noisy = truth.u_star + jnp.array([0.15, -0.10, 0.08], dtype=jnp.float64)
    w_noisy = w_star + jnp.array([[0.12, -0.05, 0.04], [-0.07, 0.09, -0.03]], dtype=jnp.float64)

    # Double robustness at rho = 1: bias vanishes if EITHER u = u* OR W = W*
    bias_exact_u = theoretical_conditional_bias(truth, truth.u_star, w_noisy, rho=1.0)
    bias_exact_w = theoretical_conditional_bias(truth, u_noisy, w_star, rho=1.0)
    np.testing.assert_allclose(np.asarray(bias_exact_u), 0.0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(bias_exact_w), 0.0, atol=1e-13)

    # General rho: conditional expectation a + B u + rho W (b - A u) - g matches Theorem 3
    for rho in (0.0, 0.4, 1.0):
        cond_exp = truth.a + truth.B @ u_noisy + rho * (w_noisy @ (truth.b - truth.A @ u_noisy))
        expected_bias = theoretical_conditional_bias(truth, u_noisy, w_noisy, rho=rho)
        np.testing.assert_allclose(np.asarray(cond_exp - truth.g), np.asarray(expected_bias), atol=1e-13)


def test_theorem5_quadratic_spectral_filter() -> None:
    eigvals = jnp.array([0.05, 0.2, 1.0, 4.0], dtype=jnp.float64)
    delta = 0.25

    f0 = spectral_filter_value(eigvals, delta=delta, rho=0.0)
    f1 = spectral_filter_value(eigvals, delta=delta, rho=1.0)

    rel_err_0 = 1.0 - eigvals * f0
    rel_err_1 = 1.0 - eigvals * f1
    expected_0 = delta / (eigvals + delta)
    expected_1 = (delta / (eigvals + delta)) ** 2

    np.testing.assert_allclose(np.asarray(rel_err_0), np.asarray(expected_0), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rel_err_1), np.asarray(expected_1), rtol=1e-12)
    assert bool(jnp.all(rel_err_1 < rel_err_0))


def test_algorithm1_matrix_free_matches_explicit_and_guardrail() -> None:
    mdp = FiniteTwoPhaseMDP(FiniteMDPConfig(seed=4))
    phi = jnp.array([0.1, 0.2], dtype=jnp.float64)
    truth = mdp.ground_truth(phi)

    pilot = mdp.sample_trajectories(jax.random.key(101), phi, truth.theta, num_trajectories=1000)
    eval_b = mdp.sample_trajectories(jax.random.key(102), phi, truth.theta, num_trajectories=1000)

    delta = 0.2
    rho = 0.75
    res = ghe_estimate(
        pilot=pilot,
        eval_batch=eval_b,
        rho=rho,
        delta=delta,
        pilot_mode="fisher",
        eval_mode="hessian",
        rescale_pilot=True,
    )

    # Compare against explicit matrix solve using same gamma
    p_stats = compute_batch_stats(pilot)
    e_stats = compute_batch_stats(eval_b)
    m_mat = float(res.pilot_scale) * p_stats.F_hat + delta * jnp.eye(mdp.d_dim, dtype=jnp.float64)
    u_ref = jnp.linalg.solve(m_mat, p_stats.b_hat)
    w_mat = jnp.linalg.solve(m_mat, p_stats.B_hat.T).T
    g_ref = e_stats.a_hat + e_stats.B_hat @ u_ref + rho * (w_mat @ (e_stats.b_hat - e_stats.A_hat @ u_ref))

    np.testing.assert_allclose(np.asarray(res.g_hat), np.asarray(g_ref), rtol=1e-7, atol=1e-8)
    assert not bool(res.cg_indefinite)

    # Guardrail triggers when threshold is tiny, falling back to rho_eff == 0
    res_guard = ghe_estimate(
        pilot=pilot,
        eval_batch=eval_b,
        rho=1.0,
        delta=delta,
        pilot_mode="fisher",
        eval_mode="hessian",
        guardrail_ratio=1e-6,
    )
    assert bool(res_guard.guardrail_triggered)
    assert float(res_guard.rho_effective) == 0.0

    # CG cleanly detects negative curvature on an indefinite matrix without NaNs
    indef_mat = jnp.diag(jnp.array([-2.0, 1.0, 3.0], dtype=jnp.float64))
    rhs = jnp.array([1.0, 0.5, -0.5], dtype=jnp.float64)
    sol, indef_flag = cg_solve(lambda v: indef_mat @ v, rhs)
    assert bool(indef_flag)
    assert bool(jnp.all(jnp.isfinite(sol)))


def test_cross_fitting_plugin_and_oracle_rho_are_finite() -> None:
    mdp = FiniteTwoPhaseMDP(FiniteMDPConfig(seed=5))
    phi = jnp.array([-0.2, 0.15], dtype=jnp.float64)
    truth = mdp.ground_truth(phi)

    batch = mdp.sample_trajectories(jax.random.key(201), phi, truth.theta, num_trajectories=800)
    large_eval = mdp.sample_trajectories(jax.random.key(202), phi, truth.theta, num_trajectories=5000)

    cf_res = cross_fitted_ghe(batch, rho=1.0, delta=0.2, pilot_mode="fisher", eval_mode="hessian", rescale_pilot=True)
    emp_g, emp_rho = cross_fitted_empirical_rho_ghe(
        batch, delta=0.2, pilot_mode="fisher", eval_mode="hessian", rescale_pilot=True
    )
    plug_g = plugin_estimate(batch, delta=0.0)
    rho_star, mse_star, mse_zero = oracle_rho_and_mse(
        truth,
        pilot=batch.slice(0, 400),
        large_eval_sample=large_eval,
        n_eval=400,
        delta=0.2,
        pilot_mode="fisher",
        eval_mode="hessian",
        rescale_pilot=True,
    )

    assert bool(jnp.all(jnp.isfinite(cf_res.g_hat)))
    assert bool(jnp.all(jnp.isfinite(emp_g)))
    assert bool(jnp.all(jnp.isfinite(plug_g)))
    assert 0.0 <= float(emp_rho) <= 1.0
    assert 0.0 <= rho_star <= 1.0
    assert mse_star <= mse_zero + 1e-12


def test_constant_baseline_unbiased_and_reduces_lqr_variance() -> None:
    """Verify E[(R_F - c)(S_F S_F^T + K_F)] == -A is unbiased while reducing LQR variance."""
    lqr = StochasticDesignLQR(LQRConfig(horizon=3, cond_scale=1.0))
    phi = jnp.array([0.15, -0.10], dtype=jnp.float64)
    truth = lqr.ground_truth(phi)
    j_l_exact, j_f_exact = lqr.exact_objectives(phi, truth.theta)

    # 1. Exact unbiasedness of E[S_F S_F^T + K_F] = 0 -> baseline shift changes expectation by 0
    big_batch = lqr.sample_trajectories(jax.random.key(301), phi, truth.theta, num_trajectories=80_000)
    sf_outer = jnp.einsum("ni,nj->nij", big_batch.s_f, big_batch.s_f)
    score_hess_identity = jnp.mean(sf_outer + big_batch.k_f, axis=0)
    np.testing.assert_allclose(np.asarray(score_hess_identity), 0.0, atol=0.15)

    # 2. Across Monte Carlo batches, constant mean-return baseline strictly reduces variance of A_hat
    keys = jax.random.split(jax.random.key(302), 120)

    def trial_pair(k: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        b = lqr.sample_trajectories(k, phi, truth.theta, num_trajectories=500)
        st0 = compute_batch_stats(b, baseline_l=0.0, baseline_f=0.0)
        stc = compute_batch_stats(b, baseline_l=float(j_l_exact), baseline_f=float(j_f_exact))
        return st0.A_hat, stc.A_hat, st0.b_hat, stc.b_hat

    a0, ac, b0, bc = jax.jit(jax.vmap(trial_pair))(keys)
    var_a0 = float(jnp.mean(jnp.sum((a0 - jnp.mean(a0, axis=0)) ** 2, axis=(1, 2))))
    var_ac = float(jnp.mean(jnp.sum((ac - jnp.mean(ac, axis=0)) ** 2, axis=(1, 2))))
    var_b0 = float(jnp.mean(jnp.sum((b0 - jnp.mean(b0, axis=0)) ** 2, axis=1)))
    var_bc = float(jnp.mean(jnp.sum((bc - jnp.mean(bc, axis=0)) ** 2, axis=1)))

    # Mean with baseline still matches exact A and b
    np.testing.assert_allclose(np.asarray(jnp.mean(ac, axis=0)), np.asarray(truth.A), atol=0.35)
    np.testing.assert_allclose(np.asarray(jnp.mean(bc, axis=0)), np.asarray(truth.b), atol=0.15)
    # Variance with constant mean-return baseline is strictly lower than uncentered baseline=0
    assert var_ac < var_a0
    assert var_bc < var_b0


def test_influence_vectors_match_ghe_estimate_and_psd_cov() -> None:
    mdp = FiniteTwoPhaseMDP(FiniteMDPConfig(seed=6))
    phi = jnp.array([0.1, -0.2], dtype=jnp.float64)
    truth = mdp.ground_truth(phi)
    pilot = mdp.sample_trajectories(jax.random.key(401), phi, truth.theta, num_trajectories=600)
    eval_b = mdp.sample_trajectories(jax.random.key(402), phi, truth.theta, num_trajectories=800)

    res = ghe_estimate(pilot, eval_b, rho=1.0, delta=0.15, pilot_mode="hessian", eval_mode="hessian")
    g_inf, cov_mean, indef = ghe_eval_influence_vectors(
        pilot, eval_b, rho=1.0, delta=0.15, pilot_mode="hessian", eval_mode="hessian"
    )
    np.testing.assert_allclose(np.asarray(g_inf), np.asarray(res.g_hat), rtol=1e-7, atol=1e-8)
    assert not bool(indef)
    assert bool(jnp.all(jnp.linalg.eigvalsh(cov_mean) >= -1e-12))
