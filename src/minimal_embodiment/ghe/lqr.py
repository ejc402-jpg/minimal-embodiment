"""Continuous stochastic Gaussian leader-follower LQR for GHE validation.

Phase 1 (Leader): samples continuous design vector m ~ N(phi, sigma_L^2 I_p).
  Design m enters the control effectiveness matrix B_dyn(m) of a 2D linear system.
Phase 2 (Follower): executes a linear-Gaussian feedback controller
  u_t ~ N(K_theta x_t, sigma_F^2 I_{n_u}) over horizon H.

Follower return R_F is negative LQR cost. Leader return R_L subtracts an extra
design penalty and control-energy weight so R_L != R_F and b = grad_theta J_L != 0
at the follower optimum theta*(phi) (Remark 1).

Exact ground-truth (a, b, B, A, g) are computed to float64 machine precision by
combining exact conditional Gaussian covariance propagation with Gauss-Hermite
quadrature over m ~ N(phi, sigma_L^2 I_p).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from minimal_embodiment.ghe.estimators import GroundTruth, TrajectoryScores


@dataclass(frozen=True)
class LQRConfig:
    """Configuration for the continuous leader-follower LQR benchmark."""

    horizon: int = 3
    sigma_l: float = 0.20  # Leader policy std (controls exploration over design m).
    sigma_f: float = 0.35  # Follower policy exploration std.
    sigma_w: float = 0.15  # Process noise std.
    sigma_x0: float = 0.60  # Initial state std.
    cond_scale: float = 1.0  # Scales second control channel's cost/gain to tune mu.
    leader_ctrl_extra: float = 0.80  # Extra control energy weight in R_L so b != 0.
    leader_design_cost: float = 0.35  # Quadratic design penalty in R_L.
    quad_nodes: int = 9  # Exact for polynomials up to degree 17 in each coordinate.


class StochasticDesignLQR:
    """2D state, 2D control, 2D design LQR with exact analytical ground truth."""

    def __init__(self, config: LQRConfig | None = None) -> None:
        self.config = config or LQRConfig()
        cfg = self.config
        if cfg.horizon < 1 or cfg.cond_scale <= 0.0:
            raise ValueError("horizon must be >= 1 and cond_scale must be > 0.")

        self.state_dim = 2
        self.action_dim = 2
        self.p_dim = 2
        self.d_dim = self.action_dim * self.state_dim  # Flattened K_theta (2x2 -> 4)

        # Stable 2D linear dynamics
        self.a_dyn = jnp.array([[0.85, 0.15], [0.0, 0.80]], dtype=jnp.float64)
        # Design m = (m0, m1) scales actuation along channels 0 and 1 (with cond_scale on channel 1).
        self.b0 = jnp.array([[0.65, 0.05], [0.05, 0.65 * np.sqrt(cfg.cond_scale)]], dtype=jnp.float64)
        self.b1 = jnp.array([[0.25, 0.04], [0.0, 0.06 * np.sqrt(cfg.cond_scale)]], dtype=jnp.float64)
        self.b2 = jnp.array([[0.04, 0.0], [0.04, 0.25 * np.sqrt(cfg.cond_scale)]], dtype=jnp.float64)

        # Follower LQR cost matrices (state + control)
        self.q_f = jnp.diag(jnp.array([1.0, cfg.cond_scale], dtype=jnp.float64))
        self.q_term = jnp.diag(jnp.array([1.5, 1.5 * cfg.cond_scale], dtype=jnp.float64))
        self.r_ctrl_f = jnp.diag(jnp.array([0.4, 0.4 * cfg.cond_scale], dtype=jnp.float64))

        # Extra leader control-energy cost so R_L != R_F and b != 0 at theta*
        self.delta_r_ctrl = jnp.diag(
            jnp.array([cfg.leader_ctrl_extra, 0.5 * cfg.leader_ctrl_extra], dtype=jnp.float64)
        )

        # Gauss-Hermite nodes/weights for standard normal N(0, 1)
        nodes_1d, weights_1d = np.polynomial.hermite.hermgauss(cfg.quad_nodes)
        # Convert physicist Hermite integral int f(x) exp(-x^2) dx -> E_{z ~ N(0,1)}[f(z)]
        z_1d = np.sqrt(2.0) * nodes_1d
        w_1d = weights_1d / np.sqrt(np.pi)
        grid_z0, grid_z1 = np.meshgrid(z_1d, z_1d, indexing="ij")
        grid_w = np.outer(w_1d, w_1d)
        self._gh_z = jnp.asarray(
            np.stack([grid_z0.ravel(), grid_z1.ravel()], axis=-1), dtype=jnp.float64
        )
        self._gh_w = jnp.asarray(grid_w.ravel(), dtype=jnp.float64)

    def _b_matrix(self, m: jax.Array) -> jax.Array:
        return self.b0 + m[0] * self.b1 + m[1] * self.b2

    def _conditional_objectives(
        self,
        m: jax.Array,
        theta: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Exact E[R_L | m], E[R_F | m] via Gaussian second-moment propagation."""
        cfg = self.config
        k_mat = theta.reshape((self.action_dim, self.state_dim))
        b_mat = self._b_matrix(m)
        a_cl = self.a_dyn + b_mat @ k_mat

        cov_x = (cfg.sigma_x0**2) * jnp.eye(self.state_dim, dtype=jnp.float64)
        cov_w = (cfg.sigma_w**2) * jnp.eye(self.state_dim, dtype=jnp.float64)
        cov_eps = (cfg.sigma_f**2) * jnp.eye(self.action_dim, dtype=jnp.float64)

        cost_f = jnp.asarray(0.0, dtype=jnp.float64)
        extra_ctrl_cost = jnp.asarray(0.0, dtype=jnp.float64)

        for _ in range(cfg.horizon):
            # E[x_t^T Q x_t] = tr(Q cov_x)
            # E[u_t^T R u_t] = tr(R (K cov_x K^T + sigma_F^2 I))
            cov_u = k_mat @ cov_x @ k_mat.T + cov_eps
            cost_f = cost_f + jnp.trace(self.q_f @ cov_x) + jnp.trace(self.r_ctrl_f @ cov_u)
            extra_ctrl_cost = extra_ctrl_cost + jnp.trace(self.delta_r_ctrl @ cov_u)
            cov_x = a_cl @ cov_x @ a_cl.T + b_mat @ cov_eps @ b_mat.T + cov_w

        cost_f = cost_f + jnp.trace(self.q_term @ cov_x)
        j_f_m = -cost_f
        j_l_m = j_f_m - cfg.leader_design_cost * jnp.sum(m**2) - extra_ctrl_cost
        return j_l_m, j_f_m

    def exact_objectives(self, phi: jax.Array, theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Exact (J_L(phi, theta), J_F(phi, theta)) via 2D Gauss-Hermite quadrature."""
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta_arr = jnp.asarray(theta, dtype=jnp.float64)
        m_nodes = phi_arr[None, :] + self.config.sigma_l * self._gh_z
        j_l_nodes, j_f_nodes = jax.vmap(lambda m: self._conditional_objectives(m, theta_arr))(m_nodes)
        return jnp.sum(self._gh_w * j_l_nodes), jnp.sum(self._gh_w * j_f_nodes)

    def exact_fisher(self, phi: jax.Array, theta: jax.Array) -> jax.Array:
        """Exact follower Fisher matrix I_F = E[S_F S_F^T] = (1/sigma_F^2) sum_t E[x_t x_t^T] kron I."""
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta_arr = jnp.asarray(theta, dtype=jnp.float64)
        cfg = self.config
        k_mat = theta_arr.reshape((self.action_dim, self.state_dim))
        cov_w = (cfg.sigma_w**2) * jnp.eye(self.state_dim, dtype=jnp.float64)
        cov_eps = (cfg.sigma_f**2) * jnp.eye(self.action_dim, dtype=jnp.float64)

        def cond_sum_cov_x(m: jax.Array) -> jax.Array:
            b_mat = self._b_matrix(m)
            a_cl = self.a_dyn + b_mat @ k_mat
            cov_x = (cfg.sigma_x0**2) * jnp.eye(self.state_dim, dtype=jnp.float64)
            acc = jnp.zeros_like(cov_x)
            for _ in range(cfg.horizon):
                acc = acc + cov_x
                cov_x = a_cl @ cov_x @ a_cl.T + b_mat @ cov_eps @ b_mat.T + cov_w
            return acc

        m_nodes = phi_arr[None, :] + cfg.sigma_l * self._gh_z
        sum_cov_nodes = jax.vmap(cond_sum_cov_x)(m_nodes)
        mean_sum_cov = jnp.tensordot(self._gh_w, sum_cov_nodes, axes=(0, 0))
        # Since theta = vec(K) in row-major order (action_dim, state_dim),
        # S_F = (1/sigma_F^2) sum_t vec(eps_t x_t^T), so E[S_F S_F^T] = (1/sigma_F^2) (I_{n_u} kron E[sum x_t x_t^T]).
        return (1.0 / (cfg.sigma_f**2)) * jnp.kron(
            jnp.eye(self.action_dim, dtype=jnp.float64), mean_sum_cov
        )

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
            neg_h = -hess_fn(theta)
            min_eig = float(jnp.min(jnp.linalg.eigvalsh(neg_h)))
            damp = 0.0 if min_eig > 1e-8 else (abs(min_eig) + 1e-4)
            step = jnp.linalg.solve(neg_h + damp * jnp.eye(self.d_dim, dtype=jnp.float64), g)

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
        theta = (
            self.solve_follower_optimum(phi_arr)
            if theta_star is None
            else jnp.asarray(theta_star, dtype=jnp.float64)
        )

        def j_l_fn(ph: jax.Array, th: jax.Array) -> jax.Array:
            return self.exact_objectives(ph, th)[0]

        def j_f_fn(ph: jax.Array, th: jax.Array) -> jax.Array:
            return self.exact_objectives(ph, th)[1]

        a = jax.grad(j_l_fn, argnums=0)(phi_arr, theta)
        b = jax.grad(j_l_fn, argnums=1)(phi_arr, theta)
        B = jax.jacfwd(jax.grad(j_f_fn, argnums=0), argnums=1)(phi_arr, theta)
        A = -jax.hessian(j_f_fn, argnums=1)(phi_arr, theta)
        fisher = self.exact_fisher(phi_arr, theta)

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
        """Sample i.i.d. LQR trajectories and compute exact Proposition 2 scores & K_F."""
        cfg = self.config
        phi_arr = jnp.asarray(phi, dtype=jnp.float64)
        theta_arr = jnp.asarray(theta, dtype=jnp.float64)
        k_mat = theta_arr.reshape((self.action_dim, self.state_dim))
        inv_var_l = 1.0 / (cfg.sigma_l**2)
        inv_var_f = 1.0 / (cfg.sigma_f**2)
        eye_u = jnp.eye(self.action_dim, dtype=jnp.float64)

        k_m, k_x0, k_eps, k_w = jax.random.split(key, 4)
        m_noise = cfg.sigma_l * jax.random.normal(k_m, (num_trajectories, self.p_dim), dtype=jnp.float64)
        m_samples = phi_arr[None, :] + m_noise
        x0_samples = cfg.sigma_x0 * jax.random.normal(
            k_x0, (num_trajectories, self.state_dim), dtype=jnp.float64
        )
        eps_samples = cfg.sigma_f * jax.random.normal(
            k_eps, (num_trajectories, cfg.horizon, self.action_dim), dtype=jnp.float64
        )
        w_samples = cfg.sigma_w * jax.random.normal(
            k_w, (num_trajectories, cfg.horizon, self.state_dim), dtype=jnp.float64
        )

        def single_traj(
            m: jax.Array,
            x0: jax.Array,
            eps_seq: jax.Array,
            w_seq: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            b_mat = self._b_matrix(m)

            def step_fn(
                carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
                inputs: tuple[jax.Array, jax.Array],
            ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
                x, cost_f, extra_cost, s_f_acc, sum_xx = carry
                eps_t, w_t = inputs
                u_t = k_mat @ x + eps_t

                stage_f = x @ self.q_f @ x + u_t @ self.r_ctrl_f @ u_t
                stage_extra = u_t @ self.delta_r_ctrl @ u_t

                # grad_K log pi(u_t | x_t) = (1/sigma_F^2) * eps_t x_t^T
                s_f_t = inv_var_f * jnp.outer(eps_t, x).reshape((self.d_dim,))
                xx_t = jnp.outer(x, x)

                x_next = self.a_dyn @ x + b_mat @ u_t + w_t
                return (
                    x_next,
                    cost_f + stage_f,
                    extra_cost + stage_extra,
                    s_f_acc + s_f_t,
                    sum_xx + xx_t,
                ), None

            init_carry = (
                x0,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.zeros((self.d_dim,), dtype=jnp.float64),
                jnp.zeros((self.state_dim, self.state_dim), dtype=jnp.float64),
            )
            (x_final, cost_f, extra_cost, s_f, sum_xx), _ = jax.lax.scan(
                step_fn, init_carry, (eps_seq, w_seq)
            )
            cost_f = cost_f + x_final @ self.q_term @ x_final
            r_f = -cost_f
            r_l = r_f - cfg.leader_design_cost * jnp.sum(m**2) - extra_cost
            s_l = inv_var_l * (m - phi_arr)
            # K_F = grad^2_theta log pi_theta^F(tau_F) = -(1/sigma_F^2) (I_{n_u} kron sum_t x_t x_t^T)
            k_f = -inv_var_f * jnp.kron(eye_u, sum_xx)
            return r_l, r_f, s_l, s_f, k_f

        r_l, r_f, s_l, s_f, k_f = jax.vmap(single_traj)(
            m_samples, x0_samples, eps_samples, w_samples
        )
        return TrajectoryScores(r_l=r_l, r_f=r_f, s_l=s_l, s_f=s_f, k_f=k_f)
