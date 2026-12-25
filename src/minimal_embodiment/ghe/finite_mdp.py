"""Exact-ground-truth 2-phase discrete leader-follower MDP for GHE validation.

Phase 1 (Leader): samples discrete design m in {0, ..., M-1} from softmax([phi, 0]).
Phase 2 (Follower): executes two steps (a0, a1) from a shared stationary softmax
policy pi_theta^F(a) = softmax([theta, 0]), yielding a strictly interior maximizer
theta*(phi) whenever the pairwise interaction matrix Q_m is positive definite.

Because the trajectory space has size M * K^2, exact expectations and exact
ground-truth derivatives (a, b, B, A, g = a + B A^{-1} b) are computed to
float64 machine precision by enumeration, while `sample_trajectories` produces
exact Proposition 2 score vectors (S_L, S_F) and log-policy Hessians (K_F).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from minimal_embodiment.ghe.estimators import GroundTruth, TrajectoryScores


@dataclass(frozen=True)
class FiniteMDPConfig:
    """Configuration for the 2-phase finite leader-follower MDP."""

    num_designs: int = 3
    num_actions: int = 4
    cond_scale: float = 1.0  # Scales smallest curvature direction to tune mu = lambda_min(A).
    action_cost_weight: float = 0.65  # Misalignment so b = grad_theta J_L != 0 at theta*.
    design_cost_weight: float = 0.25
    seed: int = 0


def _softmax_with_zero_anchor(logits: jax.Array) -> jax.Array:
    """Identifiable softmax mapping R^{K-1} -> Delta^K by fixing the last logit to 0."""
    full = jnp.concatenate([logits, jnp.zeros((1,), dtype=logits.dtype)], axis=0)
    return jax.nn.softmax(full)


def _softmax_logprob_score_hessian(
    logits: jax.Array,
    action: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact score grad_logits log pi(a) and Hessian grad^2_logits log pi(a) for anchored softmax.

    For p = softmax([logits, 0]) and d = len(logits):
      grad log p_a = e_a[:d] - p[:d]
      grad^2 log p_a = -(diag(p[:d]) - p[:d] p[:d]^T)
    Note that the Hessian of log-softmax does not depend on `action`.
    """
    d = logits.shape[0]
    p = _softmax_with_zero_anchor(logits)
    p_free = p[:d]
    one_hot = jax.nn.one_hot(action, d + 1, dtype=logits.dtype)[:d]
    score = one_hot - p_free
    hess = -(jnp.diag(p_free) - jnp.outer(p_free, p_free))
    return score, hess


class FiniteTwoPhaseMDP:
    """Two-phase finite leader-follower MDP with exact enumeration ground truth."""

    def __init__(self, config: FiniteMDPConfig | None = None) -> None:
        self.config = config or FiniteMDPConfig()
        cfg = self.config
        if cfg.num_designs < 2 or cfg.num_actions < 2:
            raise ValueError("num_designs and num_actions must each be >= 2.")
        if cfg.cond_scale <= 0.0:
            raise ValueError("cond_scale must be strictly positive.")

        self.p_dim = cfg.num_designs - 1
        self.d_dim = cfg.num_actions - 1

        rng = np.random.default_rng(cfg.seed)
        m_cnt, k_cnt = cfg.num_designs, cfg.num_actions

        # Build follower reward table R_F[m, a0, a1] = r_m[a0] + r_m[a1] - Q_m[a0, a1]
        # where Q_m is diagonal with spectrum scaled by cond_scale so lambda_min(A) is tunable.
        # Keep the largest penalty scale fixed at ~2.0 and scale the weakest direction by cond_scale.
        spectrum = np.geomspace(2.5, 2.5 * cfg.cond_scale, num=k_cnt)
        # Ensure a0 == a1 incurs positive self-interaction penalty Q_m[a, a] so interior optimum exists.
        r_f = np.zeros((m_cnt, k_cnt, k_cnt), dtype=np.float64)
        base_pref = np.linspace(1.2, 0.7, num=k_cnt)
        for m in range(m_cnt):
            # Design-dependent preference shift so B = d^2 J_F / (d phi d theta) is non-zero.
            shift = 0.35 * rng.normal(size=(k_cnt,))
            r_m = base_pref + shift
            # Mild design-dependent curvature variation around the target spectrum.
            q_diag = spectrum * (1.0 + 0.12 * (m - 0.5 * (m_cnt - 1)))
            q_mat = np.diag(q_diag)
            r_f[m] = r_m[:, None] + r_m[None, :] - q_mat

        # Leader return R_L = R_F - design_cost(m) - action_cost(a0, a1)
        # Action cost makes b = grad_theta J_L(phi, theta*) != 0 at follower optimum (Remark 1).
        design_costs = cfg.design_cost_weight * np.linspace(0.0, 1.0, num=m_cnt)
        action_costs = cfg.action_cost_weight * np.linspace(0.0, 1.0, num=k_cnt)
        r_l = r_f - design_costs[:, None, None] - 0.5 * (
            action_costs[None, :, None] + action_costs[None, None, :]
        )

        self.r_f = jnp.asarray(r_f, dtype=jnp.float64)
        self.r_l = jnp.asarray(r_l, dtype=jnp.float64)

    def exact_objectives(self, phi: jax.Array, theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Exact (J_L(phi, theta), J_F(phi, theta)) by full trajectory enumeration."""
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta_arr = jnp.asarray(theta, dtype=jnp.float64)
        pi_l = _softmax_with_zero_anchor(phi_arr)  # (M,)
        pi_f = _softmax_with_zero_anchor(theta_arr)  # (K,)
        # Joint probability over (m, a0, a1)
        joint_p = pi_l[:, None, None] * pi_f[None, :, None] * pi_f[None, None, :]
        j_l = jnp.sum(joint_p * self.r_l)
        j_f = jnp.sum(joint_p * self.r_f)
        return j_l, j_f

    def solve_follower_optimum(
        self,
        phi: jax.Array,
        theta_init: jax.Array | None = None,
        max_iter: int = 80,
        tol: float = 1e-12,
    ) -> jax.Array:
        """Solve theta*(phi) = argmax_theta J_F(phi, theta) via damped Newton's method."""
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta = (
            jnp.zeros((self.d_dim,), dtype=jnp.float64)
            if theta_init is None
            else jnp.asarray(theta_init, dtype=jnp.float64)
        )

        def j_f_fn(th: jax.Array) -> jax.Array:
            return self.exact_objectives(phi_arr, th)[1]

        grad_fn = jax.jit(jax.grad(j_f_fn))
        hess_fn = jax.jit(jax.hessian(j_f_fn))

        for _ in range(max_iter):
            g = grad_fn(theta)
            if float(jnp.linalg.norm(g)) < tol:
                break
            h = hess_fn(theta)
            # We maximize J_F, so -H should be positive definite; add damping if needed.
            neg_h = -h
            eigvals = jnp.linalg.eigvalsh(neg_h)
            min_eig = float(jnp.min(eigvals))
            damp = 0.0 if min_eig > 1e-8 else (abs(min_eig) + 1e-4)
            step = jnp.linalg.solve(neg_h + damp * jnp.eye(self.d_dim, dtype=jnp.float64), g)

            # Backtracking line search to guarantee ascent.
            curr_val = float(j_f_fn(theta))
            alpha = 1.0
            while alpha > 1e-8:
                cand = theta + alpha * step
                if float(j_f_fn(cand)) >= curr_val - 1e-14:
                    theta = cand
                    break
                alpha *= 0.5
        return theta

    def ground_truth(self, phi: jax.Array, theta_star: jax.Array | None = None) -> GroundTruth:
        """Compute exact float64 ground-truth (a, b, B, A, g = a + B A^{-1} b)."""
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta = self.solve_follower_optimum(phi_arr) if theta_star is None else jnp.asarray(theta_star, dtype=jnp.float64)

        def j_l_fn(ph: jax.Array, th: jax.Array) -> jax.Array:
            return self.exact_objectives(ph, th)[0]

        def j_f_fn(ph: jax.Array, th: jax.Array) -> jax.Array:
            return self.exact_objectives(ph, th)[1]

        a = jax.grad(j_l_fn, argnums=0)(phi_arr, theta)
        b = jax.grad(j_l_fn, argnums=1)(phi_arr, theta)
        # B[i, j] = d^2 J_F / (d phi_i d theta_j)
        B = jax.jacfwd(jax.grad(j_f_fn, argnums=0), argnums=1)(phi_arr, theta)
        A = -jax.hessian(j_f_fn, argnums=1)(phi_arr, theta)

        # Exact Fisher matrix I_F = E[S_F S_F^T] = -E[K_F]
        # For two independent action draws per episode, Fisher = 2 * (diag(p_free) - p_free p_free^T).
        p_free = _softmax_with_zero_anchor(theta)[: self.d_dim]
        fisher = 2.0 * (jnp.diag(p_free) - jnp.outer(p_free, p_free))

        u_star = jnp.linalg.solve(A, b)
        g = a + B @ u_star
        eigvals = jnp.linalg.eigvalsh(A)
        mu = float(jnp.min(eigvals))
        cond = float(jnp.max(eigvals) / jnp.maximum(jnp.min(eigvals), 1e-15))

        return GroundTruth(
            phi=phi_arr,
            theta=theta,
            a=a,
            b=b,
            B=B,
            A=A,
            fisher=fisher,
            u_star=u_star,
            g=g,
            mu=mu,
            condition_number=cond,
        )

    def sample_trajectories(
        self,
        key: jax.Array,
        phi: jax.Array,
        theta: jax.Array,
        num_trajectories: int,
    ) -> TrajectoryScores:
        """Sample i.i.d. trajectories and compute exact Proposition 2 score statistics."""
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta_arr = jnp.asarray(theta, dtype=jnp.float64)

        full_phi = jnp.concatenate([phi_arr, jnp.zeros((1,), dtype=jnp.float64)])
        full_theta = jnp.concatenate([theta_arr, jnp.zeros((1,), dtype=jnp.float64)])

        k_m, k_a0, k_a1 = jax.random.split(key, 3)
        m_idx = jax.random.categorical(k_m, full_phi, shape=(num_trajectories,))
        a0_idx = jax.random.categorical(k_a0, full_theta, shape=(num_trajectories,))
        a1_idx = jax.random.categorical(k_a1, full_theta, shape=(num_trajectories,))

        r_l = self.r_l[m_idx, a0_idx, a1_idx]
        r_f = self.r_f[m_idx, a0_idx, a1_idx]

        # Leader scores S_L (N, p)
        s_l, _ = jax.vmap(lambda m: _softmax_logprob_score_hessian(phi_arr, m))(m_idx)

        # Follower scores S_F = S_F(a0) + S_F(a1) and Hessian K_F = K_F(a0) + K_F(a1)
        s_f0, k_f0 = jax.vmap(lambda a: _softmax_logprob_score_hessian(theta_arr, a))(a0_idx)
        s_f1, k_f1 = jax.vmap(lambda a: _softmax_logprob_score_hessian(theta_arr, a))(a1_idx)
        s_f = s_f0 + s_f1
        k_f = k_f0 + k_f1

        return TrajectoryScores(r_l=r_l, r_f=r_f, s_l=s_l, s_f=s_f, k_f=k_f)
