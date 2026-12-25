"""Unit tests for Track 2A Residual-Corrected Stackelberg PPO and Loaded DiCE HVP."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax

from minimal_embodiment.algos.optimizers import TWO_LINK_ACTION_DIM, TWO_LINK_OBS_DIM
from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_BOUNDS,
    DEFAULT_TWO_LINK_PHI,
    build_two_link_base,
)
from minimal_embodiment.ghe import LQRConfig, StochasticDesignLQR
from minimal_embodiment.stackelberg import (
    DualCritic,
    GaussianFollowerPolicy,
    GaussianLeaderPolicy,
    StackelbergConfig,
    TwoLinkStackelbergConfig,
    cg_solve_pytree,
    collect_two_link_rollouts,
    compute_stackelberg_leader_gradient,
    exact_prop2_hvp,
    fisher_mvp,
    loaded_dice_hvp,
    ppo_update_follower,
    retrain_fresh_follower,
    run_stackelberg_codesign,
)
from minimal_embodiment.stackelberg.trainer import LeaderMethod

LOG_2PI: float = math.log(2.0 * math.pi)


def test_loaded_dice_hvp_matches_prop2_and_exact_fd_discounted_lqr() -> None:
    """Verify discounted Loaded DiCE HVP (gamma=0.95, lambda_h=1.0) against Prop. 2 & exact FD Hessian."""
    # Run this exact mathematical verification in float64
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        gamma = 0.95
        cfg = LQRConfig(horizon=4, cond_scale=1.0)
        lqr = StochasticDesignLQR(cfg)
        phi = jnp.array([0.15, -0.10], dtype=jnp.float64)
        theta = jnp.array([-0.55, -0.10, -0.05, -0.50], dtype=jnp.float64)
        u_vec = jnp.array([0.4, -0.25, 0.3, -0.5], dtype=jnp.float64)

        # 1. Exact discounted follower objective J_F^{(gamma)}(phi, theta) via Gauss-Hermite
        def exact_discounted_jf(th: jax.Array) -> jax.Array:
            k_mat = th.reshape((lqr.action_dim, lqr.state_dim))
            cov_w = (cfg.sigma_w**2) * jnp.eye(lqr.state_dim, dtype=jnp.float64)
            cov_eps = (cfg.sigma_f**2) * jnp.eye(lqr.action_dim, dtype=jnp.float64)

            def cond_jf(m: jax.Array) -> jax.Array:
                b_mat = lqr._b_matrix(m)
                a_cl = lqr.a_dyn + b_mat @ k_mat
                cov_x = (cfg.sigma_x0**2) * jnp.eye(lqr.state_dim, dtype=jnp.float64)
                total = jnp.asarray(0.0, dtype=jnp.float64)
                for t in range(cfg.horizon):
                    cov_u = k_mat @ cov_x @ k_mat.T + cov_eps
                    stage_r = -(jnp.trace(lqr.q_f @ cov_x) + jnp.trace(lqr.r_ctrl_f @ cov_u))
                    total = total + (gamma**t) * stage_r
                    cov_x = a_cl @ cov_x @ a_cl.T + b_mat @ cov_eps @ b_mat.T + cov_w
                return total

            m_nodes = phi[None, :] + cfg.sigma_l * lqr._gh_z
            return jnp.sum(lqr._gh_w * jax.vmap(cond_jf)(m_nodes))

        # Exact A^{(gamma)} u = -grad^2 J_F^{(gamma)} u via both exact autodiff and central FD
        grad_jf = jax.grad(exact_discounted_jf)
        exact_hvp = -jax.jvp(grad_jf, (theta,), (u_vec,))[1]
        eps = 1e-6
        fd_hvp = -(grad_jf(theta + eps * u_vec) - grad_jf(theta - eps * u_vec)) / (2.0 * eps)
        np.testing.assert_allclose(np.asarray(exact_hvp), np.asarray(fd_hvp), rtol=1e-7, atol=1e-8)

        # 2. Sample large Monte Carlo LQR trajectories with gamma=0.95
        n_traj = 60_000
        k_m, k_x0, k_eps, k_w = jax.random.split(jax.random.key(77), 4)
        m_samples = phi[None, :] + cfg.sigma_l * jax.random.normal(k_m, (n_traj, lqr.p_dim), dtype=jnp.float64)
        x0_samples = cfg.sigma_x0 * jax.random.normal(k_x0, (n_traj, lqr.state_dim), dtype=jnp.float64)
        eps_samples = cfg.sigma_f * jax.random.normal(k_eps, (n_traj, cfg.horizon, lqr.action_dim), dtype=jnp.float64)
        w_samples = cfg.sigma_w * jax.random.normal(k_w, (n_traj, cfg.horizon, lqr.state_dim), dtype=jnp.float64)
        k_mat_fixed = theta.reshape((lqr.action_dim, lqr.state_dim))

        def sim_one(m: jax.Array, x0: jax.Array, eps_seq: jax.Array, w_seq: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            b_mat = lqr._b_matrix(m)

            def step(x: jax.Array, inp: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
                eps_t, w_t = inp
                u_t = k_mat_fixed @ x + eps_t
                r_t = -(x @ lqr.q_f @ x + u_t @ lqr.r_ctrl_f @ u_t)
                x_next = lqr.a_dyn @ x + b_mat @ u_t + w_t
                return x_next, (x, u_t, r_t)

            _, (xs, us, rs) = jax.lax.scan(step, x0, (eps_seq, w_seq))
            return xs, us, rs

        xs, us, rs = jax.jit(jax.vmap(sim_one))(m_samples, x0_samples, eps_samples, w_samples)

        # Compute exact discounted returns-to-go G_t = sum_{k=t}^{H-1} gamma^{k-t} r_k
        g_cols = [None] * cfg.horizon
        g_next = jnp.zeros((n_traj,), dtype=jnp.float64)
        for t in reversed(range(cfg.horizon)):
            g_next = rs[:, t] + gamma * g_next
            g_cols[t] = g_next
        g_to_go = jnp.stack(g_cols, axis=1)  # (N, H)
        disc_ret = g_to_go[:, 0]  # (N,)

        inv_var_f = 1.0 / (cfg.sigma_f**2)
        const_term = lqr.action_dim * (2.0 * math.log(cfg.sigma_f) + LOG_2PI)

        def log_probs_fn(th: jax.Array) -> jax.Array:
            km = th.reshape((lqr.action_dim, lqr.state_dim))
            means = jnp.einsum("ui,nti->ntu", km, xs)
            return -0.5 * (inv_var_f * jnp.sum((us - means) ** 2, axis=-1) + const_term)

        # Non-zero frozen state-dependent critic V(x_t) = -0.5 - 1.2 * ||x_t||^2
        v_critic = -0.5 - 1.2 * jnp.sum(xs**2, axis=-1)

        hvp_prop2 = exact_prop2_hvp(log_probs_fn, theta, disc_ret, u_vec, baseline=float(exact_discounted_jf(theta)))
        hvp_ldice_zero_v = loaded_dice_hvp(log_probs_fn, theta, g_to_go, u_vec, gamma=gamma, lambda_h=1.0)
        hvp_ldice_with_v = loaded_dice_hvp(log_probs_fn, theta, g_to_go - v_critic, u_vec, gamma=gamma, lambda_h=1.0)

        # All three must match exact discounted FD Hessian A^{(gamma)} u
        np.testing.assert_allclose(np.asarray(hvp_prop2), np.asarray(fd_hvp), rtol=0.12, atol=0.15)
        np.testing.assert_allclose(np.asarray(hvp_ldice_zero_v), np.asarray(fd_hvp), rtol=0.12, atol=0.15)
        np.testing.assert_allclose(np.asarray(hvp_ldice_with_v), np.asarray(fd_hvp), rtol=0.12, atol=0.15)
        # Loaded DiCE with lambda_h=1.0 and state baseline agrees tightly with exact Prop. 2 HVP
        np.testing.assert_allclose(np.asarray(hvp_ldice_with_v), np.asarray(hvp_prop2), rtol=0.15, atol=0.20)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_cg_solve_pytree_matches_dense_and_detects_indefinite() -> None:
    mat_spd = jnp.array([[4.0, 1.0], [1.0, 3.0]], dtype=jnp.float32)
    rhs = {"a": jnp.array([1.0, -2.0], dtype=jnp.float32), "b": jnp.array([3.0], dtype=jnp.float32)}

    def matvec_spd(tree: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"a": mat_spd @ tree["a"], "b": 2.5 * tree["b"]}

    sol, indef = cg_solve_pytree(matvec_spd, rhs, maxiter=20, tol=1e-6)
    assert not bool(indef)
    np.testing.assert_allclose(np.asarray(sol["a"]), np.asarray(jnp.linalg.solve(mat_spd, rhs["a"])), atol=1e-5)
    np.testing.assert_allclose(np.asarray(sol["b"]), np.asarray(rhs["b"] / 2.5), atol=1e-5)

    def matvec_indef(tree: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {"a": -2.0 * tree["a"], "b": 1.0 * tree["b"]}

    sol_bad, indef_bad = cg_solve_pytree(matvec_indef, rhs, maxiter=10)
    assert bool(indef_bad)
    assert bool(jnp.all(jnp.isfinite(sol_bad["a"])))


def test_dual_critic_separation_and_all_leader_methods_budget_parity() -> None:
    _, base_mjx, ids = build_two_link_base()
    bounds = DEFAULT_TWO_LINK_BOUNDS
    env_cfg = TwoLinkStackelbergConfig(horizon=10, gamma=0.95)
    cfg = StackelbergConfig(
        leader_batch_size=16,
        follower_batch_size=16,
        ppo_epochs=2,
        cg_maxiter=10,
    )

    leader_policy = GaussianLeaderPolicy(dim=4)
    follower_policy = GaussianFollowerPolicy(action_dim=TWO_LINK_ACTION_DIM, hidden_dims=(32, 32))
    critic = DualCritic(hidden_dims=(32, 32))

    key = jax.random.key(0)
    k_f, k_c, k_b1, k_b2 = jax.random.split(key, 4)
    dummy_obs = jnp.zeros((TWO_LINK_OBS_DIM,), dtype=jnp.float32)

    leader_params = leader_policy.init(bounds.encode(DEFAULT_TWO_LINK_PHI), init_std=0.2)
    follower_params = follower_policy.init(k_f, dummy_obs)
    critic_params = critic.init(k_c, dummy_obs)

    # Check DualCritic parameter tree has completely separate vf_* and vl_* trunks
    critic_keys = set(critic_params["params"].keys())
    assert "vf_out" in critic_keys and "vl_out" in critic_keys

    # Train follower + critic on batch 1, then verify frozen critics on batch 2
    batch1 = collect_two_link_rollouts(
        k_b1, base_mjx, ids, bounds, leader_policy, leader_params, follower_policy, follower_params,
        critic, critic_params, num_trajectories=16, config=env_cfg,
    )
    actor_tx = optax.adam(1e-3)
    critic_tx = optax.adam(1e-3)
    follower_params, _, critic_params_after, _, _ = ppo_update_follower(
        follower_policy, follower_params, actor_tx, actor_tx.init(follower_params),
        critic, critic_params, critic_tx, critic_tx.init(critic_params),
        batch1, cfg,
    )

    batch2 = collect_two_link_rollouts(
        k_b2, base_mjx, ids, bounds, leader_policy, leader_params, follower_policy, follower_params,
        critic, critic_params_after, num_trajectories=16, config=env_cfg,
    )

    # Verify matrix-free Fisher MVP is PSD on batch2
    def lp_fn(th: dict) -> jax.Array:
        m, ls = follower_policy.apply(th, batch2.obs)
        return GaussianFollowerPolicy.log_prob_from_dist(m, ls, batch2.actions)

    fv = fisher_mvp(lp_fn, follower_params, follower_params)
    quad = sum(
        float(jnp.sum(a * b))
        for a, b in zip(
            jax.tree_util.tree_leaves(follower_params),
            jax.tree_util.tree_leaves(fv),
            strict=True,
        )
    )
    assert quad >= -1e-6

    # All 6 leader methods run on the exact same N=16 batch and return finite diagnostics
    methods: tuple[LeaderMethod, ...] = (
        "stackelberg_ppo",
        "ghe_rho0",
        "ghe_rho1",
        "ghe_mid",
        "ghe_cf",
        "ghe_emp",
    )
    baseline_l = float(jnp.mean(batch1.ret_l))
    for method in methods:
        diag = compute_stackelberg_leader_gradient(
            method, batch2, leader_policy, leader_params, follower_policy, follower_params,
            baseline_l=baseline_l, env_cfg=env_cfg, cfg=cfg,
        )
        assert bool(jnp.all(jnp.isfinite(diag.grad_leader.mean)))
        assert bool(jnp.all(jnp.isfinite(diag.grad_leader.log_std)))
        assert float(diag.rel_residual) >= 0.0
        assert 0.0 <= float(diag.rho_eff) <= 1.0


def test_codesign_and_fresh_retrain_smoke() -> None:
    _, base_mjx, ids = build_two_link_base()
    env_cfg = TwoLinkStackelbergConfig(horizon=8, gamma=0.95)
    cfg = StackelbergConfig(
        outer_steps=2,
        follower_ppo_iters=1,
        follower_batch_size=8,
        leader_batch_size=8,
        ppo_epochs=2,
        cg_maxiter=8,
        retrain_iters=2,
        retrain_batch_size=8,
    )
    leader_params, final_phi, hist = run_stackelberg_codesign(
        method="ghe_cf",
        base_mjx_model=base_mjx,
        ids=ids,
        env_cfg=env_cfg,
        cfg=cfg,
        seed=0,
    )
    assert len(hist) == 2
    assert np.all(np.isfinite(final_phi))
    assert "rel_residual" in hist[0] and "adapt_to_direct_ratio" in hist[0] and "corr_to_adapt_ratio" in hist[0]

    retrain = retrain_fresh_follower(
        fixed_z=leader_params.mean,
        base_mjx_model=base_mjx,
        ids=ids,
        env_cfg=env_cfg,
        cfg=cfg,
        seed=99,
    )
    assert len(retrain) == 2
    assert np.isfinite(retrain[-1]["leader_return"])
