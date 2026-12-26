"""Residual-Corrected Stackelberg PPO trainer (Track 2A — Paper Sec. 4.1 & Sec. 5.2).

Enforces:
- Critic separation & independence: separate V^F / V^L trunks fitted ONLY on prior
  follower PPO rollouts and strictly frozen during the leader GHE split-batch step.
- Exact discounted Loaded DiCE HVP (outer gamma**t weight, lambda_h=1.0 default) for
  unbiased matrix-free A_hat u in the evaluation residual r = b_hat - A_hat u.
- Strict total-trajectory budget parity N = m + n across vanilla Stackelberg PPO,
  single-split GHE (rho=0, rho=1, intermediate rho), 2-fold cross-fitted GHE, and
  out-of-fold empirical rho_hat.
- Stage 4 diagnostics + fresh-controller PPO retraining on discovered final phi*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from mujoco import mjx

from minimal_embodiment.algos.optimizers import TWO_LINK_ACTION_DIM, TWO_LINK_OBS_DIM
from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_BOUNDS,
    DEFAULT_TWO_LINK_PHI,
    Bounds,
    TwoLinkIds,
)
from minimal_embodiment.stackelberg.dice import (
    _pytree_add,
    cg_solve_pytree,
    fisher_mvp,
    loaded_dice_hvp,
    pytree_l2_norm,
)
from minimal_embodiment.stackelberg.policies import (
    DualCritic,
    GaussianFollowerPolicy,
    GaussianLeaderPolicy,
    LeaderParams,
)
from minimal_embodiment.stackelberg.rollout import (
    RolloutBatch,
    TwoLinkStackelbergConfig,
    collect_two_link_rollouts,
    slice_rollout_batch,
)

LeaderMethod = Literal[
    "stackelberg_ppo",
    "ghe_rho0",
    "ghe_rho1",
    "ghe_mid",
    "ghe_cf",
    "ghe_emp",
]


@dataclass(frozen=True)
class StackelbergConfig:
    """Hyperparameters for Track 2A Stackelberg PPO co-design and retraining."""

    outer_steps: int = 12
    follower_ppo_iters: int = 3  # Follower PPO updates per outer step (also trains critics)
    follower_batch_size: int = 64  # Trajectories per follower PPO iteration
    leader_batch_size: int = 64  # Fixed total N = m + n across ALL leader methods
    pilot_frac: float = 0.375  # Single-split pilot fraction m / N
    ppo_epochs: int = 4
    ppo_clip_eps: float = 0.2
    entropy_coef: float = 1e-3
    actor_lr: float = 3e-3
    critic_lr: float = 5e-3
    leader_lr: float = 8e-2
    leader_init_std: float = 0.22
    damping_delta: float = 0.25
    scale_fisher_by_return: bool = True  # Scale pilot Fisher as s * F_tilde + delta * I (s = max(mean(|R_F|), 1))
    rho_mid: float = 0.5
    rho_cf: float = 1.0
    lambda_h: float = 1.0  # Loaded DiCE causal decay (1.0 = strictly unbiased)
    guardrail_ratio: float = 5.0  # Alg. 1 Step 5 fallback to rho=0 if ||r||/||b_hat|| > ratio
    cg_maxiter: int = 20
    cg_tol: float = 1e-5
    retrain_iters: int = 12  # Fresh-controller PPO retraining iterations on final phi*
    retrain_batch_size: int = 64


class LeaderGradDiagnostics(NamedTuple):
    """Leader gradient pytree plus Stage 4 telemetry."""

    grad_leader: LeaderParams
    rel_residual: jax.Array
    guardrail_triggered: jax.Array
    adapt_to_direct_ratio: jax.Array
    corr_to_adapt_ratio: jax.Array
    cg_indefinite: jax.Array
    rho_eff: jax.Array
    direct_norm: jax.Array
    adapt_norm: jax.Array
    corr_norm: jax.Array


def _batch_log_probs(
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    obs: jax.Array,
    actions: jax.Array,
) -> jax.Array:
    """Evaluate per-step log pi_theta^F(a_{i,t} | s_{i,t}) of shape (N, H)."""
    mean, log_std = follower_policy.apply(follower_params, obs)
    return GaussianFollowerPolicy.log_prob_from_dist(mean, log_std, actions)


def _discounted_actor_grad(
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    obs: jax.Array,
    actions: jax.Array,
    centered_returns_to_go: jax.Array,
    gamma: float,
) -> Any:
    """Unbiased discounted score gradient E[sum_t gamma^t grad log pi(a_t|s_t) (G_t - V(s_t))]."""
    horizon = obs.shape[1]
    discounts = jnp.power(jnp.asarray(gamma, dtype=obs.dtype), jnp.arange(horizon, dtype=obs.dtype))
    weights = jax.lax.stop_gradient(discounts[None, :] * centered_returns_to_go)

    def surrogate(th: Any) -> jax.Array:
        lp = _batch_log_probs(follower_policy, th, obs, actions)
        return jnp.mean(jnp.sum(weights * lp, axis=1))

    return jax.grad(surrogate)(follower_params)


def _cross_hessian_vec_product(
    leader_policy: GaussianLeaderPolicy,
    leader_params: LeaderParams,
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    batch: RolloutBatch,
    vec_u: Any,
    gamma: float,
) -> tuple[LeaderParams, jax.Array]:
    """Matrix-free B_hat @ u = E[S_L(tau_L) (g_F(tau_F)^T u)] using frozen V^F.

    Returns (B_hat @ u as LeaderParams, per-trajectory scalar g_F(tau_i)^T u of shape (N,)).
    """
    horizon = batch.obs.shape[1]
    discounts = jnp.power(jnp.asarray(gamma, dtype=batch.obs.dtype), jnp.arange(horizon, dtype=batch.obs.dtype))
    weights = jax.lax.stop_gradient(discounts[None, :] * (batch.g_f - batch.v_f))

    def per_traj_surrogate(th: Any) -> jax.Array:
        lp = _batch_log_probs(follower_policy, th, batch.obs, batch.actions)
        return jnp.sum(weights * lp, axis=1)  # (N,)

    _, gf_dot_u = jax.jvp(per_traj_surrogate, (follower_params,), (vec_u,))  # (N,)
    s_mean, s_log_std = leader_policy.score(leader_params, batch.z_samples)
    bu_mean = jnp.mean(s_mean * gf_dot_u[:, None], axis=0)
    bu_log_std = jnp.mean(s_log_std * gf_dot_u[:, None], axis=0)
    return LeaderParams(mean=bu_mean, log_std=bu_log_std), gf_dot_u


def _direct_leader_grad(
    leader_policy: GaussianLeaderPolicy,
    leader_params: LeaderParams,
    batch: RolloutBatch,
    baseline_l: float | jax.Array,
) -> tuple[LeaderParams, jax.Array, jax.Array]:
    """Unbiased direct leader gradient a_hat = E[S_L(z) (R_L - baseline_l)].

    Uses a morphology-independent constant baseline from prior follower-training
    rollouts so a_hat remains strictly unbiased even when s_0 depends on morphology.
    """
    s_mean, s_log_std = leader_policy.score(leader_params, batch.z_samples)
    centered_rl = batch.ret_l - baseline_l
    a_mean = jnp.mean(s_mean * centered_rl[:, None], axis=0)
    a_log_std = jnp.mean(s_log_std * centered_rl[:, None], axis=0)
    return LeaderParams(mean=a_mean, log_std=a_log_std), s_mean, s_log_std


def _leader_params_norm(lp: LeaderParams) -> jax.Array:
    return jnp.sqrt(jnp.maximum(jnp.sum(lp.mean**2) + jnp.sum(lp.log_std**2), 1e-30))


def _leader_params_add(a: LeaderParams, b: LeaderParams, scale_b: float | jax.Array = 1.0) -> LeaderParams:
    return LeaderParams(mean=a.mean + scale_b * b.mean, log_std=a.log_std + scale_b * b.log_std)


def _single_split_ghe_grad(
    pilot: RolloutBatch,
    eval_batch: RolloutBatch,
    leader_policy: GaussianLeaderPolicy,
    leader_params: LeaderParams,
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    rho: float | jax.Array,
    baseline_l: float | jax.Array,
    env_cfg: TwoLinkStackelbergConfig,
    cfg: StackelbergConfig,
) -> LeaderGradDiagnostics:
    """Algorithm 1 matrix-free leader gradient on one (pilot, eval) split."""
    gamma = env_cfg.gamma

    def pilot_lp_fn(th: Any) -> jax.Array:
        return _batch_log_probs(follower_policy, th, pilot.obs, pilot.actions)

    def eval_lp_fn(th: Any) -> jax.Array:
        return _batch_log_probs(follower_policy, th, eval_batch.obs, eval_batch.actions)

    def pilot_fisher_op(v: Any) -> Any:
        s_scale = (
            jnp.maximum(jnp.mean(jnp.abs(pilot.ret_f)), jnp.asarray(1.0, dtype=pilot.ret_f.dtype))
            if cfg.scale_fisher_by_return
            else jnp.asarray(1.0, dtype=pilot.ret_f.dtype)
        )
        scaled_fv = jax.tree_util.tree_map(lambda x: s_scale * x, fisher_mvp(pilot_lp_fn, follower_params, v))
        return _pytree_add(scaled_fv, v, cfg.damping_delta)

    # 1. Pilot solve: (F_tilde + delta I) u = b_tilde (using frozen V^L)
    b_tilde = _discounted_actor_grad(
        follower_policy, follower_params, pilot.obs, pilot.actions, pilot.g_l - pilot.v_l, gamma
    )
    u, indef1 = cg_solve_pytree(pilot_fisher_op, b_tilde, maxiter=cfg.cg_maxiter, tol=cfg.cg_tol)

    # 2. Eval quantities: a_hat, B_hat u, b_hat, and unbiased Loaded DiCE A_hat u
    a_hat, _, _ = _direct_leader_grad(leader_policy, leader_params, eval_batch, baseline_l)
    b_hat_u, _ = _cross_hessian_vec_product(
        leader_policy, leader_params, follower_policy, follower_params, eval_batch, u, gamma
    )
    b_hat = _discounted_actor_grad(
        follower_policy, follower_params, eval_batch.obs, eval_batch.actions, eval_batch.g_l - eval_batch.v_l, gamma
    )
    a_eval_u = loaded_dice_hvp(
        eval_lp_fn,
        follower_params,
        eval_batch.g_f - eval_batch.v_f,
        u,
        gamma=gamma,
        lambda_h=cfg.lambda_h,
    )
    residual = _pytree_add(b_hat, a_eval_u, -1.0)

    # 3. Step 5 relative-residual guardrail
    b_hat_norm = jnp.maximum(pytree_l2_norm(b_hat), jnp.asarray(1e-12, dtype=eval_batch.obs.dtype))
    rel_res = pytree_l2_norm(residual) / b_hat_norm
    triggered = rel_res > jnp.asarray(cfg.guardrail_ratio, dtype=rel_res.dtype)
    rho_arr = jnp.asarray(rho, dtype=rel_res.dtype)
    rho_eff = jnp.where(triggered, jnp.asarray(0.0, dtype=rel_res.dtype), rho_arr)

    # 4. Second pilot solve: (F_tilde + delta I) w = r, then corr = rho_eff * B_tilde w
    w, indef2 = cg_solve_pytree(pilot_fisher_op, residual, maxiter=cfg.cg_maxiter, tol=cfg.cg_tol)
    b_tilde_w, _ = _cross_hessian_vec_product(
        leader_policy, leader_params, follower_policy, follower_params, pilot, w, gamma
    )
    corr = LeaderParams(mean=rho_eff * b_tilde_w.mean, log_std=rho_eff * b_tilde_w.log_std)
    grad_leader = _leader_params_add(_leader_params_add(a_hat, b_hat_u), corr)

    direct_norm = _leader_params_norm(a_hat)
    adapt_norm = _leader_params_norm(b_hat_u)
    corr_norm = _leader_params_norm(corr)
    return LeaderGradDiagnostics(
        grad_leader=grad_leader,
        rel_residual=rel_res,
        guardrail_triggered=triggered,
        adapt_to_direct_ratio=adapt_norm / jnp.maximum(direct_norm, 1e-12),
        corr_to_adapt_ratio=corr_norm / jnp.maximum(adapt_norm, 1e-12),
        cg_indefinite=indef1 | indef2,
        rho_eff=rho_eff,
        direct_norm=direct_norm,
        adapt_norm=adapt_norm,
        corr_norm=corr_norm,
    )


def _fold_influence_moments(
    pilot: RolloutBatch,
    eval_batch: RolloutBatch,
    leader_policy: GaussianLeaderPolicy,
    leader_params: LeaderParams,
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    baseline_l: float | jax.Array,
    env_cfg: TwoLinkStackelbergConfig,
    cfg: StackelbergConfig,
) -> tuple[LeaderParams, LeaderParams, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute fold mean X0, mean X1, and sample moments (v01, v11) for out-of-fold empirical rho_hat.

    Uses exact dual solves (F_tilde + delta I) v_k = B_tilde_k^T for each of the 2p
    leader coordinates (2p = 8 for two_link) so X1_i = W (b_i - A_i u) is evaluated
    per trajectory without ever forming a d x d matrix.
    """
    gamma = env_cfg.gamma
    p_dim = leader_policy.dim

    def pilot_lp_fn(th: Any) -> jax.Array:
        return _batch_log_probs(follower_policy, th, pilot.obs, pilot.actions)

    def eval_lp_fn(th: Any) -> jax.Array:
        return _batch_log_probs(follower_policy, th, eval_batch.obs, eval_batch.actions)

    def pilot_fisher_op(v: Any) -> Any:
        s_scale = (
            jnp.maximum(jnp.mean(jnp.abs(pilot.ret_f)), jnp.asarray(1.0, dtype=pilot.ret_f.dtype))
            if cfg.scale_fisher_by_return
            else jnp.asarray(1.0, dtype=pilot.ret_f.dtype)
        )
        scaled_fv = jax.tree_util.tree_map(lambda x: s_scale * x, fisher_mvp(pilot_lp_fn, follower_params, v))
        return _pytree_add(scaled_fv, v, cfg.damping_delta)

    # Pilot u
    b_tilde = _discounted_actor_grad(
        follower_policy, follower_params, pilot.obs, pilot.actions, pilot.g_l - pilot.v_l, gamma
    )
    u, indef_u = cg_solve_pytree(pilot_fisher_op, b_tilde, maxiter=cfg.cg_maxiter, tol=cfg.cg_tol)

    # Eval X0_i (shape (n, 2p))
    a_hat, s_mean_e, s_logstd_e = _direct_leader_grad(leader_policy, leader_params, eval_batch, baseline_l)
    b_hat_u, gf_dot_u = _cross_hessian_vec_product(
        leader_policy, leader_params, follower_policy, follower_params, eval_batch, u, gamma
    )
    s_eval = jnp.concatenate([s_mean_e, s_logstd_e], axis=-1)  # (n, 2p)
    x0_traj = s_eval * ((eval_batch.ret_l - baseline_l) + gf_dot_u)[:, None]  # (n, 2p)

    # Pilot rows of B_tilde (2p pytrees) -> dual solves v_k = (F_tilde + delta I)^{-1} B_tilde_k^T
    s_mean_p, s_logstd_p = leader_policy.score(leader_params, pilot.z_samples)
    s_pilot = jnp.concatenate([s_mean_p, s_logstd_p], axis=-1)  # (m, 2p)
    discounts = jnp.power(
        jnp.asarray(gamma, dtype=pilot.obs.dtype), jnp.arange(pilot.obs.shape[1], dtype=pilot.obs.dtype)
    )
    pilot_w_f = jax.lax.stop_gradient(discounts[None, :] * (pilot.g_f - pilot.v_f))

    # Solve dual vectors v_k for k = 0 .. 2p - 1 (small loop, 2p = 8)
    eval_w_l = jax.lax.stop_gradient(discounts[None, :] * (eval_batch.g_l - eval_batch.v_l))
    eval_w_f = jax.lax.stop_gradient(eval_batch.g_f - eval_batch.v_f)

    def eval_b_per_traj_dot(v_k: Any) -> jax.Array:
        def per_traj_l(th: Any) -> jax.Array:
            lp = _batch_log_probs(follower_policy, th, eval_batch.obs, eval_batch.actions)
            return jnp.sum(eval_w_l * lp, axis=1)

        _, dot_vals = jax.jvp(per_traj_l, (follower_params,), (v_k,))
        return dot_vals  # (n,)

    def eval_a_u_per_traj_dot(v_k: Any) -> jax.Array:
        # Per-trajectory v_k^T A_i u = -v_k^T grad^2 L_LDiCE_i(theta) u via JVP of directional deriv
        def per_traj_ldice(th: Any) -> jax.Array:
            lp = _batch_log_probs(follower_policy, th, eval_batch.obs, eval_batch.actions)
            lam = jnp.asarray(cfg.lambda_h, dtype=lp.dtype)

            def scan_w(w_prev: jax.Array, l_t: jax.Array) -> tuple[jax.Array, jax.Array]:
                w_t = lam * w_prev + l_t
                return w_t, w_t

            _, w_t = jax.lax.scan(scan_w, jnp.zeros((lp.shape[0],), dtype=lp.dtype), jnp.swapaxes(lp, 0, 1))
            w_seq = jnp.swapaxes(w_t, 0, 1)
            box = jnp.exp(w_seq - jax.lax.stop_gradient(w_seq)) - jnp.exp(
                (w_seq - lp) - jax.lax.stop_gradient(w_seq - lp)
            )
            return jnp.sum(discounts[None, :] * box * eval_w_f, axis=1)  # (n,)

        def dir_deriv_u(th: Any) -> jax.Array:
            _, du = jax.jvp(per_traj_ldice, (th,), (u,))
            return du

        _, second_dir = jax.jvp(dir_deriv_u, (follower_params,), (v_k,))
        return -second_dir  # (n,)

    x1_cols: list[jax.Array] = []
    indef_any = indef_u
    for k_idx in range(2 * p_dim):
        s_k = jax.lax.stop_gradient(s_pilot[:, k_idx])

        def row_surr(th: Any, sk: jax.Array = s_k) -> jax.Array:
            lp = _batch_log_probs(follower_policy, th, pilot.obs, pilot.actions)
            return jnp.mean(sk * jnp.sum(pilot_w_f * lp, axis=1))

        b_tilde_k = jax.grad(row_surr)(follower_params)
        v_k, indef_k = cg_solve_pytree(pilot_fisher_op, b_tilde_k, maxiter=cfg.cg_maxiter, tol=cfg.cg_tol)
        indef_any = indef_any | indef_k
        x1_cols.append(eval_b_per_traj_dot(v_k) - eval_a_u_per_traj_dot(v_k))

    x1_traj = jnp.stack(x1_cols, axis=-1)  # (n, 2p)
    mean_x0 = jnp.mean(x0_traj, axis=0)
    mean_x1 = jnp.mean(x1_traj, axis=0)

    dx0 = x0_traj - mean_x0[None, :]
    dx1 = x1_traj - mean_x1[None, :]
    denom = max(eval_batch.batch_size - 1, 1)
    v01 = jnp.sum(dx0 * dx1) / denom
    v11 = jnp.sum(dx1 * dx1) / denom

    # Relative residual diagnostic on eval batch
    b_hat = _discounted_actor_grad(
        follower_policy, follower_params, eval_batch.obs, eval_batch.actions, eval_batch.g_l - eval_batch.v_l, gamma
    )
    a_eval_u = loaded_dice_hvp(
        eval_lp_fn, follower_params, eval_batch.g_f - eval_batch.v_f, u, gamma=gamma, lambda_h=cfg.lambda_h
    )
    rel_res = pytree_l2_norm(_pytree_add(b_hat, a_eval_u, -1.0)) / jnp.maximum(pytree_l2_norm(b_hat), 1e-12)

    m0_lp = _leader_params_add(a_hat, b_hat_u)
    m1_lp = LeaderParams(mean=mean_x1[:p_dim], log_std=mean_x1[p_dim:])
    return (
        m0_lp,
        m1_lp,
        mean_x1,
        v01,
        v11,
        rel_res,
        indef_any,
        _leader_params_norm(a_hat),
        _leader_params_norm(b_hat_u),
    )


def compute_stackelberg_leader_gradient(
    method: LeaderMethod,
    batch: RolloutBatch,
    leader_policy: GaussianLeaderPolicy,
    leader_params: LeaderParams,
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    baseline_l: float | jax.Array,
    env_cfg: TwoLinkStackelbergConfig,
    cfg: StackelbergConfig,
) -> LeaderGradDiagnostics:
    """Compute leader gradient under strict total trajectory budget parity N = batch.batch_size."""
    n_total = batch.batch_size
    gamma = env_cfg.gamma

    if method == "stackelberg_ppo":
        # Vanilla Stackelberg PPO: unsplit full N trajectories, damped Fisher CG, rho=0
        def full_lp_fn(th: Any) -> jax.Array:
            return _batch_log_probs(follower_policy, th, batch.obs, batch.actions)

        def fisher_op(v: Any) -> Any:
            s_scale = (
                jnp.maximum(jnp.mean(jnp.abs(batch.ret_f)), jnp.asarray(1.0, dtype=batch.ret_f.dtype))
                if cfg.scale_fisher_by_return
                else jnp.asarray(1.0, dtype=batch.ret_f.dtype)
            )
            scaled_fv = jax.tree_util.tree_map(lambda x: s_scale * x, fisher_mvp(full_lp_fn, follower_params, v))
            return _pytree_add(scaled_fv, v, cfg.damping_delta)

        a_hat, _, _ = _direct_leader_grad(leader_policy, leader_params, batch, baseline_l)
        b_hat = _discounted_actor_grad(
            follower_policy, follower_params, batch.obs, batch.actions, batch.g_l - batch.v_l, gamma
        )
        u, indef = cg_solve_pytree(fisher_op, b_hat, maxiter=cfg.cg_maxiter, tol=cfg.cg_tol)
        b_hat_u, _ = _cross_hessian_vec_product(
            leader_policy, leader_params, follower_policy, follower_params, batch, u, gamma
        )
        # Also log relative residual against Loaded DiCE A_hat u for diagnostic parity
        a_eval_u = loaded_dice_hvp(
            full_lp_fn, follower_params, batch.g_f - batch.v_f, u, gamma=gamma, lambda_h=cfg.lambda_h
        )
        rel_res = pytree_l2_norm(_pytree_add(b_hat, a_eval_u, -1.0)) / jnp.maximum(pytree_l2_norm(b_hat), 1e-12)
        grad_leader = _leader_params_add(a_hat, b_hat_u)
        direct_norm = _leader_params_norm(a_hat)
        adapt_norm = _leader_params_norm(b_hat_u)
        zero = jnp.asarray(0.0, dtype=rel_res.dtype)
        return LeaderGradDiagnostics(
            grad_leader=grad_leader,
            rel_residual=rel_res,
            guardrail_triggered=jnp.asarray(False),
            adapt_to_direct_ratio=adapt_norm / jnp.maximum(direct_norm, 1e-12),
            corr_to_adapt_ratio=zero,
            cg_indefinite=indef,
            rho_eff=zero,
            direct_norm=direct_norm,
            adapt_norm=adapt_norm,
            corr_norm=zero,
        )

    if method in ("ghe_rho0", "ghe_rho1", "ghe_mid"):
        m_pilot = max(4, round(cfg.pilot_frac * n_total))
        pilot = slice_rollout_batch(batch, 0, m_pilot)
        eval_b = slice_rollout_batch(batch, m_pilot, n_total)
        rho_val = 0.0 if method == "ghe_rho0" else (1.0 if method == "ghe_rho1" else cfg.rho_mid)
        return _single_split_ghe_grad(
            pilot, eval_b, leader_policy, leader_params, follower_policy, follower_params,
            rho=rho_val, baseline_l=baseline_l, env_cfg=env_cfg, cfg=cfg,
        )

    if method == "ghe_cf":
        half = n_total // 2
        fold1 = slice_rollout_batch(batch, 0, half)
        fold2 = slice_rollout_batch(batch, half, 2 * half)
        d1 = _single_split_ghe_grad(
            fold1, fold2, leader_policy, leader_params, follower_policy, follower_params,
            rho=cfg.rho_cf, baseline_l=baseline_l, env_cfg=env_cfg, cfg=cfg,
        )
        d2 = _single_split_ghe_grad(
            fold2, fold1, leader_policy, leader_params, follower_policy, follower_params,
            rho=cfg.rho_cf, baseline_l=baseline_l, env_cfg=env_cfg, cfg=cfg,
        )
        grad_avg = LeaderParams(
            mean=0.5 * (d1.grad_leader.mean + d2.grad_leader.mean),
            log_std=0.5 * (d1.grad_leader.log_std + d2.grad_leader.log_std),
        )
        return LeaderGradDiagnostics(
            grad_leader=grad_avg,
            rel_residual=0.5 * (d1.rel_residual + d2.rel_residual),
            guardrail_triggered=d1.guardrail_triggered | d2.guardrail_triggered,
            adapt_to_direct_ratio=0.5 * (d1.adapt_to_direct_ratio + d2.adapt_to_direct_ratio),
            corr_to_adapt_ratio=0.5 * (d1.corr_to_adapt_ratio + d2.corr_to_adapt_ratio),
            cg_indefinite=d1.cg_indefinite | d2.cg_indefinite,
            rho_eff=0.5 * (d1.rho_eff + d2.rho_eff),
            direct_norm=0.5 * (d1.direct_norm + d2.direct_norm),
            adapt_norm=0.5 * (d1.adapt_norm + d2.adapt_norm),
            corr_norm=0.5 * (d1.corr_norm + d2.corr_norm),
        )

    if method == "ghe_emp":
        half = n_total // 2
        fold1 = slice_rollout_batch(batch, 0, half)
        fold2 = slice_rollout_batch(batch, half, 2 * half)
        m0_1, m1_1, vec1_1, v01_1, v11_1, rr1, ind1, dn1, an1 = _fold_influence_moments(
            fold1, fold2, leader_policy, leader_params, follower_policy, follower_params,
            baseline_l=baseline_l, env_cfg=env_cfg, cfg=cfg,
        )
        m0_2, m1_2, vec1_2, v01_2, v11_2, rr2, ind2, dn2, an2 = _fold_influence_moments(
            fold2, fold1, leader_policy, leader_params, follower_policy, follower_params,
            baseline_l=baseline_l, env_cfg=env_cfg, cfg=cfg,
        )

        def _oof_rho(mean_x1: jax.Array, v01: jax.Array, v11: jax.Array, rel_r: jax.Array) -> tuple[jax.Array, jax.Array]:
            sig_sq = jnp.maximum(jnp.dot(mean_x1, mean_x1) - v11 / half, 0.0)
            raw_rho = jnp.clip((sig_sq - v01 / half) / jnp.maximum(sig_sq + v11 / half, 1e-12), 0.0, 1.0)
            trig = rel_r > jnp.asarray(cfg.guardrail_ratio, dtype=rel_r.dtype)
            return jnp.where(trig, jnp.asarray(0.0, dtype=rel_r.dtype), raw_rho), trig

        rho1, trig1 = _oof_rho(vec1_2, v01_2, v11_2, rr1)
        rho2, trig2 = _oof_rho(vec1_1, v01_1, v11_1, rr2)

        g1 = _leader_params_add(m0_1, m1_1, rho1)
        g2 = _leader_params_add(m0_2, m1_2, rho2)
        grad_avg = LeaderParams(
            mean=0.5 * (g1.mean + g2.mean),
            log_std=0.5 * (g1.log_std + g2.log_std),
        )
        corr1_norm = rho1 * _leader_params_norm(m1_1)
        corr2_norm = rho2 * _leader_params_norm(m1_2)
        return LeaderGradDiagnostics(
            grad_leader=grad_avg,
            rel_residual=0.5 * (rr1 + rr2),
            guardrail_triggered=trig1 | trig2,
            adapt_to_direct_ratio=0.5 * (an1 / jnp.maximum(dn1, 1e-12) + an2 / jnp.maximum(dn2, 1e-12)),
            corr_to_adapt_ratio=0.5 * (corr1_norm / jnp.maximum(an1, 1e-12) + corr2_norm / jnp.maximum(an2, 1e-12)),
            cg_indefinite=ind1 | ind2,
            rho_eff=0.5 * (rho1 + rho2),
            direct_norm=0.5 * (dn1 + dn2),
            adapt_norm=0.5 * (an1 + an2),
            corr_norm=0.5 * (corr1_norm + corr2_norm),
        )

    raise ValueError(f"Unsupported leader method: {method}")


def ppo_update_follower(
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    actor_tx: optax.GradientTransformation,
    actor_opt_state: optax.OptState,
    critic: DualCritic,
    critic_params: Any,
    critic_tx: optax.GradientTransformation,
    critic_opt_state: optax.OptState,
    batch: RolloutBatch,
    cfg: StackelbergConfig,
) -> tuple[Any, optax.OptState, Any, optax.OptState, dict[str, float]]:
    """Run clipped PPO updates on follower actor theta and separate DualCritic (V^F, V^L)."""
    adv = batch.adv_f
    adv_norm = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)

    def actor_loss_fn(th: Any) -> jax.Array:
        mean, log_std = follower_policy.apply(th, batch.obs)
        new_lp = GaussianFollowerPolicy.log_prob_from_dist(mean, log_std, batch.actions)
        ratio = jnp.exp(new_lp - batch.old_log_probs)
        clipped = jnp.clip(ratio, 1.0 - cfg.ppo_clip_eps, 1.0 + cfg.ppo_clip_eps)
        surr = jnp.minimum(ratio * adv_norm, clipped * adv_norm)
        ent = GaussianFollowerPolicy.entropy_from_log_std(log_std)
        return -jnp.mean(surr) - cfg.entropy_coef * ent

    def critic_loss_fn(psi: Any) -> jax.Array:
        v_f, v_l = critic.apply(psi, batch.obs)
        loss_f = jnp.mean((v_f - batch.g_f) ** 2)
        loss_l = jnp.mean((v_l - batch.g_l) ** 2)
        return loss_f + loss_l

    @jax.jit
    def one_epoch(
        th: Any,
        a_opt: optax.OptState,
        psi: Any,
        c_opt: optax.OptState,
    ) -> tuple[Any, optax.OptState, Any, optax.OptState, jax.Array, jax.Array]:
        a_loss, a_grads = jax.value_and_grad(actor_loss_fn)(th)
        a_upd, a_opt = actor_tx.update(a_grads, a_opt, th)
        th = optax.apply_updates(th, a_upd)

        c_loss, c_grads = jax.value_and_grad(critic_loss_fn)(psi)
        c_upd, c_opt = critic_tx.update(c_grads, c_opt, psi)
        psi = optax.apply_updates(psi, c_upd)
        return th, a_opt, psi, c_opt, a_loss, c_loss

    last_a_loss = 0.0
    last_c_loss = 0.0
    for _ in range(cfg.ppo_epochs):
        follower_params, actor_opt_state, critic_params, critic_opt_state, a_l, c_l = one_epoch(
            follower_params, actor_opt_state, critic_params, critic_opt_state
        )
        last_a_loss = float(a_l)
        last_c_loss = float(c_l)

    return (
        follower_params,
        actor_opt_state,
        critic_params,
        critic_opt_state,
        {"actor_loss": last_a_loss, "critic_loss": last_c_loss},
    )


def run_stackelberg_codesign(
    method: LeaderMethod,
    base_mjx_model: mjx.Model,
    ids: TwoLinkIds,
    bounds: Bounds = DEFAULT_TWO_LINK_BOUNDS,
    env_cfg: TwoLinkStackelbergConfig | None = None,
    cfg: StackelbergConfig | None = None,
    seed: int = 0,
) -> tuple[LeaderParams, np.ndarray, list[dict[str, float]]]:
    """Run full Track 2A Stackelberg PPO co-design loop on two_link."""
    e_cfg = env_cfg or TwoLinkStackelbergConfig()
    s_cfg = cfg or StackelbergConfig()

    leader_policy = GaussianLeaderPolicy(dim=int(bounds.low.shape[0]))
    follower_policy = GaussianFollowerPolicy(action_dim=TWO_LINK_ACTION_DIM)
    critic = DualCritic()

    key = jax.random.key(seed)
    key, k_f, k_c = jax.random.split(key, 3)
    dummy_obs = jnp.zeros((TWO_LINK_OBS_DIM,), dtype=jnp.float32)

    leader_params = leader_policy.init(bounds.encode(DEFAULT_TWO_LINK_PHI), init_std=s_cfg.leader_init_std)
    follower_params = follower_policy.init(k_f, dummy_obs)
    critic_params = critic.init(k_c, dummy_obs)

    actor_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(s_cfg.actor_lr))
    critic_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(s_cfg.critic_lr))
    # Ascent on leader objective J_L -> negate gradient via scale(-1)
    leader_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(s_cfg.leader_lr))

    actor_opt_state = actor_tx.init(follower_params)
    critic_opt_state = critic_tx.init(critic_params)
    leader_opt_state = leader_tx.init(leader_params)

    collect_follower_jit = jax.jit(
        lambda k, lp, fp, cp: collect_two_link_rollouts(
            k, base_mjx_model, ids, bounds, leader_policy, lp, follower_policy, fp, critic, cp,
            num_trajectories=s_cfg.follower_batch_size, config=e_cfg,
        )
    )
    collect_leader_jit = jax.jit(
        lambda k, lp, fp, cp: collect_two_link_rollouts(
            k, base_mjx_model, ids, bounds, leader_policy, lp, follower_policy, fp, critic, cp,
            num_trajectories=s_cfg.leader_batch_size, config=e_cfg,
        )
    )
    leader_grad_jit = jax.jit(
        lambda b, lp, fp, bl: compute_stackelberg_leader_gradient(
            method, b, leader_policy, lp, follower_policy, fp, bl, e_cfg, s_cfg
        )
    )

    history: list[dict[str, float]] = []
    prior_baseline_l = 0.0

    for outer_step in range(s_cfg.outer_steps):
        # Phase 1: Follower PPO inner adaptation + critic fitting on separate training rollouts
        for _ in range(s_cfg.follower_ppo_iters):
            key, k_tr = jax.random.split(key)
            tr_batch = collect_follower_jit(k_tr, leader_params, follower_params, critic_params)
            prior_baseline_l = float(jnp.mean(tr_batch.ret_l))
            follower_params, actor_opt_state, critic_params, critic_opt_state, _ = ppo_update_follower(
                follower_policy,
                follower_params,
                actor_tx,
                actor_opt_state,
                critic,
                critic_params,
                critic_tx,
                critic_opt_state,
                tr_batch,
                s_cfg,
            )

        # Phase 2: Fresh leader batch with FROZEN critics (strict Alg. 1 Step 2 independence)
        key, k_ld = jax.random.split(key)
        leader_batch = collect_leader_jit(k_ld, leader_params, follower_params, critic_params)
        diag = leader_grad_jit(leader_batch, leader_params, follower_params, jnp.asarray(prior_baseline_l, dtype=jnp.float32))

        # Gradient ascent on leader params
        neg_grad = LeaderParams(mean=-diag.grad_leader.mean, log_std=-diag.grad_leader.log_std)
        l_upd, leader_opt_state = leader_tx.update(neg_grad, leader_opt_state, leader_params)
        leader_params = leader_policy.clip_params(optax.apply_updates(leader_params, l_upd))

        phi_mean = np.asarray(bounds.decode(leader_params.mean), dtype=np.float64)
        history.append(
            {
                "step": float(outer_step),
                "leader_return": float(jnp.mean(leader_batch.ret_l)),
                "follower_return": float(jnp.mean(leader_batch.ret_f)),
                "mass": float(jnp.mean(leader_batch.mass)),
                "ctrl_energy": float(jnp.mean(leader_batch.ctrl_energy)),
                "rel_residual": float(diag.rel_residual),
                "guardrail_triggered": float(diag.guardrail_triggered),
                "adapt_to_direct_ratio": float(diag.adapt_to_direct_ratio),
                "corr_to_adapt_ratio": float(diag.corr_to_adapt_ratio),
                "cg_indefinite": float(diag.cg_indefinite),
                "rho_eff": float(diag.rho_eff),
                "l1": float(phi_mean[0]),
                "l2": float(phi_mean[1]),
                "r1": float(phi_mean[2]),
                "r2": float(phi_mean[3]),
            }
        )

    final_phi = np.asarray(bounds.decode(leader_params.mean), dtype=np.float64)
    return leader_params, final_phi, history


def retrain_fresh_follower(
    fixed_z: jax.Array,
    base_mjx_model: mjx.Model,
    ids: TwoLinkIds,
    bounds: Bounds = DEFAULT_TWO_LINK_BOUNDS,
    env_cfg: TwoLinkStackelbergConfig | None = None,
    cfg: StackelbergConfig | None = None,
    seed: int = 100,
) -> list[dict[str, float]]:
    """Discard trained follower and retrain a fresh PPO controller from scratch on fixed phi*."""
    e_cfg = env_cfg or TwoLinkStackelbergConfig()
    s_cfg = cfg or StackelbergConfig()

    leader_policy = GaussianLeaderPolicy(dim=int(bounds.low.shape[0]))
    follower_policy = GaussianFollowerPolicy(action_dim=TWO_LINK_ACTION_DIM)
    critic = DualCritic()

    key = jax.random.key(seed)
    key, k_f, k_c = jax.random.split(key, 3)
    dummy_obs = jnp.zeros((TWO_LINK_OBS_DIM,), dtype=jnp.float32)
    dummy_leader = leader_policy.init(fixed_z, init_std=0.05)

    follower_params = follower_policy.init(k_f, dummy_obs)
    critic_params = critic.init(k_c, dummy_obs)
    actor_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(s_cfg.actor_lr))
    critic_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(s_cfg.critic_lr))
    actor_opt_state = actor_tx.init(follower_params)
    critic_opt_state = critic_tx.init(critic_params)

    z_fixed_arr = jnp.asarray(fixed_z, dtype=jnp.float32)
    collect_jit = jax.jit(
        lambda k, fp, cp: collect_two_link_rollouts(
            k, base_mjx_model, ids, bounds, leader_policy, dummy_leader, follower_policy, fp, critic, cp,
            num_trajectories=s_cfg.retrain_batch_size, config=e_cfg, fixed_z=z_fixed_arr,
        )
    )

    curve: list[dict[str, float]] = []
    for it in range(s_cfg.retrain_iters):
        key, k_ep = jax.random.split(key)
        batch = collect_jit(k_ep, follower_params, critic_params)
        curve.append(
            {
                "retrain_step": float(it),
                "follower_return": float(jnp.mean(batch.ret_f)),
                "leader_return": float(jnp.mean(batch.ret_l)),
                "mass": float(jnp.mean(batch.mass)),
                "ctrl_energy": float(jnp.mean(batch.ctrl_energy)),
            }
        )
        follower_params, actor_opt_state, critic_params, critic_opt_state, _ = ppo_update_follower(
            follower_policy,
            follower_params,
            actor_tx,
            actor_opt_state,
            critic,
            critic_params,
            critic_tx,
            critic_opt_state,
            batch,
            s_cfg,
        )
    return curve
