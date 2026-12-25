"""Proposition 2 score-function estimators, matrix-free Algorithm 1 GHE, and diagnostics.

Implements:
- Exact Proposition 2 trajectory score estimators (a_hat, b_hat, B_hat, A_hat, F_hat).
- Matrix-free Conjugate Gradient solver with explicit negative-curvature detection.
- Algorithm 1 split-batch GHE:
      g_hat_rho = a_hat + B_hat u + rho * B_tilde w
  where (A_tilde + delta I) u = b_tilde on pilot D_0,
        r = b_hat - A_hat u on fresh eval batch D_1,
        (A_tilde + delta I) w = r on pilot D_0,
  with optional scalar pilot rescaling (Sec. 7) and relative-residual guardrail (Alg. 1).
- 2-fold cross-fitting and out-of-fold empirical rho_hat prototype.
- Baselines: undamped full-sample plug-in (Remark 2) and damped plug-in (rho = 0).
- Exact analytical diagnostics for Theorems 3, 5, 6, and 8 (oracle rho*).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

CurvatureMode = Literal["hessian", "fisher"]


@dataclass(frozen=True)
class TrajectoryScores:
    """Per-trajectory returns and exact log-policy derivatives for a batch of N episodes."""

    r_l: jax.Array  # (N,)
    r_f: jax.Array  # (N,)
    s_l: jax.Array  # (N, p)
    s_f: jax.Array  # (N, d)
    k_f: jax.Array  # (N, d, d) = grad^2_theta log pi_theta^F(tau_F)

    @property
    def batch_size(self) -> int:
        return int(self.r_l.shape[0])

    def slice(self, start: int, end: int) -> TrajectoryScores:
        return TrajectoryScores(
            r_l=self.r_l[start:end],
            r_f=self.r_f[start:end],
            s_l=self.s_l[start:end],
            s_f=self.s_f[start:end],
            k_f=self.k_f[start:end],
        )


@dataclass(frozen=True)
class GroundTruth:
    """Exact ground-truth Stackelberg hypergradient quantities at (phi, theta*(phi))."""

    phi: jax.Array
    theta: jax.Array
    a: jax.Array
    b: jax.Array
    B: jax.Array
    A: jax.Array
    fisher: jax.Array
    u_star: jax.Array
    g: jax.Array
    mu: float
    condition_number: float


@dataclass(frozen=True)
class BatchStats:
    """Batch-averaged Proposition 2 score estimators."""

    a_hat: jax.Array  # (p,)
    b_hat: jax.Array  # (d,)
    B_hat: jax.Array  # (p, d)
    A_hat: jax.Array  # (d, d) return Hessian -E[R_F (S_F S_F^T + K_F)]
    F_hat: jax.Array  # (d, d) Fisher E[S_F S_F^T]


@dataclass(frozen=True)
class GHEResult:
    """Output and diagnostic telemetry from a single GHE evaluation."""

    g_hat: jax.Array
    u: jax.Array
    w: jax.Array
    residual: jax.Array
    rel_residual: jax.Array
    rho_effective: jax.Array
    pilot_scale: jax.Array
    guardrail_triggered: jax.Array
    cg_indefinite: jax.Array


def compute_batch_stats(
    batch: TrajectoryScores,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> BatchStats:
    """Compute Proposition 2 sample estimators from a batch of trajectories.

    Subtracting fixed constant baselines leaves all four estimators strictly unbiased
    because E[S_L] = 0, E[S_F] = 0, E[S_L S_F^T] = 0, and E[S_F S_F^T + K_F] = 0.
    """
    r_l = batch.r_l - baseline_l
    r_f = batch.r_f - baseline_f
    n = jnp.asarray(batch.r_l.shape[0], dtype=batch.r_l.dtype)

    a_hat = jnp.einsum("n,np->p", r_l, batch.s_l) / n
    b_hat = jnp.einsum("n,nd->d", r_l, batch.s_f) / n
    B_hat = jnp.einsum("n,np,nd->pd", r_f, batch.s_l, batch.s_f) / n

    # Per-trajectory outer product S_F S_F^T
    sf_outer = jnp.einsum("ni,nj->nij", batch.s_f, batch.s_f)
    A_hat = -jnp.einsum("n,nij->ij", r_f, sf_outer + batch.k_f) / n
    # Symmetrize numerically for clean floating-point arithmetic.
    A_hat = 0.5 * (A_hat + A_hat.T)
    F_hat = jnp.mean(sf_outer, axis=0)
    F_hat = 0.5 * (F_hat + F_hat.T)
    return BatchStats(a_hat=a_hat, b_hat=b_hat, B_hat=B_hat, A_hat=A_hat, F_hat=F_hat)


def matrix_free_mvp(
    batch: TrajectoryScores,
    vec: jax.Array,
    mode: CurvatureMode = "hessian",
    baseline_f: float | jax.Array = 0.0,
) -> jax.Array:
    """Matrix-free curvature-vector product A_hat @ vec or F_hat @ vec."""
    n = jnp.asarray(batch.r_l.shape[0], dtype=batch.r_l.dtype)
    sf_dot_v = jnp.einsum("nd,d->n", batch.s_f, vec)
    if mode == "fisher":
        return jnp.einsum("n,nd->d", sf_dot_v, batch.s_f) / n
    r_f = batch.r_f - baseline_f
    kf_v = jnp.einsum("nij,j->ni", batch.k_f, vec)
    return -jnp.einsum("n,nd->d", r_f, sf_dot_v[:, None] * batch.s_f + kf_v) / n


def cg_solve(
    matvec: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    maxiter: int | None = None,
    tol: float = 1e-10,
) -> tuple[jax.Array, jax.Array]:
    """Matrix-free Conjugate Gradient with explicit negative-curvature detection.

    Returns (solution, indefinite_detected). If p^T M p <= 0 occurs on a noisy
    indefinite Hessian pilot, stops cleanly at the last safe iterate and sets
    `indefinite_detected = True` rather than diverging to NaN.
    """
    d = rhs.shape[0]
    steps = max(2 * d, 10) if maxiter is None else maxiter
    dtype = rhs.dtype

    x0 = jnp.zeros_like(rhs)
    r0 = rhs
    p0 = r0
    rs0 = jnp.dot(r0, r0)
    rhs_norm_sq = jnp.maximum(rs0, jnp.asarray(1e-30, dtype=dtype))
    tol_sq = (tol**2) * rhs_norm_sq

    def body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
        x, r, p, rs_old, done, indef = carry
        mp = matvec(p)
        p_mp = jnp.dot(p, mp)

        already_converged = rs_old <= tol_sq
        bad_curv = (~already_converged) & (p_mp <= jnp.asarray(1e-14, dtype=dtype))
        should_stop = done | already_converged | bad_curv

        safe_denom = jnp.where(should_stop, jnp.asarray(1.0, dtype=dtype), p_mp)
        alpha = jnp.where(should_stop, jnp.asarray(0.0, dtype=dtype), rs_old / safe_denom)
        x_new = x + alpha * p
        r_new = r - alpha * mp
        rs_new = jnp.dot(r_new, r_new)
        beta = jnp.where(
            should_stop | (rs_old <= jnp.asarray(1e-30, dtype=dtype)),
            jnp.asarray(0.0, dtype=dtype),
            rs_new / jnp.maximum(rs_old, jnp.asarray(1e-30, dtype=dtype)),
        )
        p_new = jnp.where(should_stop, p, r_new + beta * p)
        return (
            x_new,
            r_new,
            p_new,
            jnp.where(should_stop, rs_old, rs_new),
            should_stop,
            indef | bad_curv,
        ), None

    init_carry = (
        x0,
        r0,
        p0,
        rs0,
        jnp.asarray(False),
        jnp.asarray(False),
    )
    (x_final, _, _, _, _, indef), _ = jax.lax.scan(body, init_carry, None, length=steps)
    return x_final, indef


def _compute_pilot_scale(
    pilot: TrajectoryScores,
    pilot_stats: BatchStats,
    pilot_mode: CurvatureMode,
    delta: float,
    rescale_pilot: bool,
    baseline_f: float | jax.Array = 0.0,
) -> jax.Array:
    """Optional scalar pilot rescaling gamma aligning Fisher pilot to return Hessian (Sec. 7).

    Uses a Rayleigh-quotient match on the pilot batch D_0 only (preserving exact
    independence from the evaluation batch D_1), clamped to stay strictly positive.
    """
    dtype = pilot.r_l.dtype
    if not rescale_pilot or pilot_mode != "fisher":
        return jnp.asarray(1.0, dtype=dtype)

    # Probe direction u0 from unscaled damped Fisher solve on pilot D_0
    u0, _ = cg_solve(
        lambda v: matrix_free_mvp(pilot, v, mode="fisher") + delta * v,
        pilot_stats.b_hat,
    )
    num = jnp.dot(u0, matrix_free_mvp(pilot, u0, mode="hessian", baseline_f=baseline_f))
    den = jnp.maximum(
        jnp.dot(u0, matrix_free_mvp(pilot, u0, mode="fisher")),
        jnp.asarray(1e-12, dtype=dtype),
    )
    gamma = num / den
    # Keep strictly positive and bounded away from zero so noisy pilot Hessian estimates
    # never collapse gamma * F_tilde toward zero and blow up the inverse.
    return jnp.where(
        gamma > jnp.asarray(0.05, dtype=dtype),
        jnp.clip(gamma, jnp.asarray(0.1, dtype=dtype), jnp.asarray(20.0, dtype=dtype)),
        jnp.asarray(1.0, dtype=dtype),
    )


def ghe_estimate(
    pilot: TrajectoryScores,
    eval_batch: TrajectoryScores,
    rho: float | jax.Array = 1.0,
    delta: float = 0.1,
    pilot_mode: CurvatureMode = "hessian",
    eval_mode: CurvatureMode = "hessian",
    rescale_pilot: bool = False,
    guardrail_ratio: float | None = None,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
    cg_maxiter: int | None = None,
    cg_tol: float = 1e-10,
) -> GHEResult:
    """Matrix-free Algorithm 1 Generalized Hypergradient Estimator.

    1. Solve (gamma * A_tilde + delta * I) u = b_tilde on pilot D_0 via CG.
    2. Evaluate fresh residual r = b_hat - A_hat u on eval batch D_1.
    3. Guardrail: if ||r|| / ||b_hat|| > guardrail_ratio, set rho_eff = 0.
    4. Solve (gamma * A_tilde + delta * I) w = r on pilot D_0 via CG.
    5. Return g_hat = a_hat + B_hat u + rho_eff * B_tilde w.
    """
    dtype = pilot.r_l.dtype
    pilot_stats = compute_batch_stats(pilot, baseline_l=baseline_l, baseline_f=baseline_f)
    eval_stats = compute_batch_stats(eval_batch, baseline_l=baseline_l, baseline_f=baseline_f)

    gamma = _compute_pilot_scale(
        pilot=pilot,
        pilot_stats=pilot_stats,
        pilot_mode=pilot_mode,
        delta=delta,
        rescale_pilot=rescale_pilot,
        baseline_f=baseline_f,
    )

    def pilot_op(v: jax.Array) -> jax.Array:
        return gamma * matrix_free_mvp(pilot, v, mode=pilot_mode, baseline_f=baseline_f) + delta * v

    # Solve 1: (gamma * A_tilde + delta * I) u = b_tilde
    u, indef1 = cg_solve(pilot_op, pilot_stats.b_hat, maxiter=cg_maxiter, tol=cg_tol)

    # Fresh residual on eval batch D_1 (never inverted!)
    a_eval_u = matrix_free_mvp(eval_batch, u, mode=eval_mode, baseline_f=baseline_f)
    residual = eval_stats.b_hat - a_eval_u

    b_norm = jnp.maximum(jnp.linalg.norm(eval_stats.b_hat), jnp.asarray(1e-12, dtype=dtype))
    rel_residual = jnp.linalg.norm(residual) / b_norm

    rho_arr = jnp.asarray(rho, dtype=dtype)
    if guardrail_ratio is not None:
        triggered = rel_residual > jnp.asarray(guardrail_ratio, dtype=dtype)
        rho_eff = jnp.where(triggered, jnp.asarray(0.0, dtype=dtype), rho_arr)
    else:
        triggered = jnp.asarray(False)
        rho_eff = rho_arr

    # Solve 2: (gamma * A_tilde + delta * I) w = r
    w, indef2 = cg_solve(pilot_op, residual, maxiter=cg_maxiter, tol=cg_tol)

    g_hat = eval_stats.a_hat + eval_stats.B_hat @ u + rho_eff * (pilot_stats.B_hat @ w)
    return GHEResult(
        g_hat=g_hat,
        u=u,
        w=w,
        residual=residual,
        rel_residual=rel_residual,
        rho_effective=rho_eff,
        pilot_scale=gamma,
        guardrail_triggered=triggered,
        cg_indefinite=indef1 | indef2,
    )


def cross_fitted_ghe(
    batch: TrajectoryScores,
    rho: float | jax.Array = 1.0,
    delta: float = 0.1,
    pilot_mode: CurvatureMode = "hessian",
    eval_mode: CurvatureMode = "hessian",
    rescale_pilot: bool = False,
    guardrail_ratio: float | None = None,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> GHEResult:
    """2-fold cross-fitted GHE using every trajectory in both pilot and eval roles."""
    n_total = batch.batch_size
    half = n_total // 2
    fold1 = batch.slice(0, half)
    fold2 = batch.slice(half, 2 * half)

    res1 = ghe_estimate(
        pilot=fold1,
        eval_batch=fold2,
        rho=rho,
        delta=delta,
        pilot_mode=pilot_mode,
        eval_mode=eval_mode,
        rescale_pilot=rescale_pilot,
        guardrail_ratio=guardrail_ratio,
        baseline_l=baseline_l,
        baseline_f=baseline_f,
    )
    res2 = ghe_estimate(
        pilot=fold2,
        eval_batch=fold1,
        rho=rho,
        delta=delta,
        pilot_mode=pilot_mode,
        eval_mode=eval_mode,
        rescale_pilot=rescale_pilot,
        guardrail_ratio=guardrail_ratio,
        baseline_l=baseline_l,
        baseline_f=baseline_f,
    )
    return GHEResult(
        g_hat=0.5 * (res1.g_hat + res2.g_hat),
        u=0.5 * (res1.u + res2.u),
        w=0.5 * (res1.w + res2.w),
        residual=0.5 * (res1.residual + res2.residual),
        rel_residual=0.5 * (res1.rel_residual + res2.rel_residual),
        rho_effective=0.5 * (res1.rho_effective + res2.rho_effective),
        pilot_scale=0.5 * (res1.pilot_scale + res2.pilot_scale),
        guardrail_triggered=res1.guardrail_triggered | res2.guardrail_triggered,
        cg_indefinite=res1.cg_indefinite | res2.cg_indefinite,
    )


def _eval_fold_moments(
    pilot: TrajectoryScores,
    eval_batch: TrajectoryScores,
    delta: float,
    pilot_mode: CurvatureMode,
    eval_mode: CurvatureMode,
    rescale_pilot: bool,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute per-trajectory X0_i = a_i + B_i u and X1_i = W (b_i - A_i u) for empirical rho_hat."""
    pilot_stats = compute_batch_stats(pilot, baseline_l=baseline_l, baseline_f=baseline_f)
    gamma = _compute_pilot_scale(
        pilot=pilot,
        pilot_stats=pilot_stats,
        pilot_mode=pilot_mode,
        delta=delta,
        rescale_pilot=rescale_pilot,
        baseline_f=baseline_f,
    )
    a_pilot = gamma * (pilot_stats.A_hat if pilot_mode == "hessian" else pilot_stats.F_hat)
    d = a_pilot.shape[0]
    m_mat = a_pilot + delta * jnp.eye(d, dtype=a_pilot.dtype)
    u = jnp.linalg.solve(m_mat, pilot_stats.b_hat)
    # W = B_tilde M^{-1} (small d in controlled Track 1 validation)
    w_mat = jnp.linalg.solve(m_mat, pilot_stats.B_hat.T).T

    r_l = eval_batch.r_l - baseline_l
    r_f = eval_batch.r_f - baseline_f

    # X0_i = R_L_i S_L_i + (R_F_i (S_F_i^T u)) S_L_i
    sf_u = jnp.einsum("nd,d->n", eval_batch.s_f, u)
    x0 = (r_l + r_f * sf_u)[:, None] * eval_batch.s_l  # (n, p)

    # r_i = R_L_i S_F_i - A_i u
    b_i = r_l[:, None] * eval_batch.s_f
    if eval_mode == "fisher":
        au_i = sf_u[:, None] * eval_batch.s_f
    else:
        kf_u = jnp.einsum("nij,j->ni", eval_batch.k_f, u)
        au_i = -r_f[:, None] * (sf_u[:, None] * eval_batch.s_f + kf_u)
    r_i = b_i - au_i
    x1 = jnp.einsum("pd,nd->np", w_mat, r_i)  # (n, p)

    mean_x0 = jnp.mean(x0, axis=0)
    mean_x1 = jnp.mean(x1, axis=0)
    dx0 = x0 - mean_x0[None, :]
    dx1 = x1 - mean_x1[None, :]
    n = eval_batch.r_l.shape[0]
    denom = max(n - 1, 1)
    v01 = jnp.sum(dx0 * dx1) / denom
    v11 = jnp.sum(dx1 * dx1) / denom
    return mean_x0, mean_x1, v01, v11


def cross_fitted_empirical_rho_ghe(
    batch: TrajectoryScores,
    delta: float = 0.1,
    pilot_mode: CurvatureMode = "hessian",
    eval_mode: CurvatureMode = "hessian",
    rescale_pilot: bool = False,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Out-of-fold empirical rho_hat prototype (Deliverable 2).

    Splits batch into 2 folds; estimates rho_hat for fold k using only the
    complementary fold's residual signal-to-noise statistics so rho_hat remains
    independent of the fold's evaluation noise.
    """
    half = batch.batch_size // 2
    fold1 = batch.slice(0, half)
    fold2 = batch.slice(half, 2 * half)

    m0_1, m1_1, v01_1, v11_1 = _eval_fold_moments(
        pilot=fold1,
        eval_batch=fold2,
        delta=delta,
        pilot_mode=pilot_mode,
        eval_mode=eval_mode,
        rescale_pilot=rescale_pilot,
        baseline_l=baseline_l,
        baseline_f=baseline_f,
    )
    m0_2, m1_2, v01_2, v11_2 = _eval_fold_moments(
        pilot=fold2,
        eval_batch=fold1,
        delta=delta,
        pilot_mode=pilot_mode,
        eval_mode=eval_mode,
        rescale_pilot=rescale_pilot,
        baseline_l=baseline_l,
        baseline_f=baseline_f,
    )

    def _rho_from_stats(mean_x1: jax.Array, v01: jax.Array, v11: jax.Array, n_eval: int) -> jax.Array:
        # Unbiased estimate of ||beta_1||^2 = ||E[X_1]||^2 using ||mean(X_1)||^2 - v11 / n
        sig_sq = jnp.maximum(jnp.dot(mean_x1, mean_x1) - v11 / n_eval, 0.0)
        num = sig_sq - v01 / n_eval
        den = jnp.maximum(sig_sq + v11 / n_eval, 1e-12)
        return jnp.clip(num / den, 0.0, 1.0)

    # Out-of-fold weights: fold 1 eval uses rho estimated from fold 2, and vice versa.
    rho_for_fold1 = _rho_from_stats(m1_2, v01_2, v11_2, half)
    rho_for_fold2 = _rho_from_stats(m1_1, v01_1, v11_1, half)

    g1 = m0_1 + rho_for_fold1 * m1_1
    g2 = m0_2 + rho_for_fold2 * m1_2
    return 0.5 * (g1 + g2), 0.5 * (rho_for_fold1 + rho_for_fold2)


def plugin_estimate(
    batch: TrajectoryScores,
    delta: float = 0.0,
    curvature_mode: CurvatureMode = "hessian",
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> jax.Array:
    """Full-sample plug-in baseline: a_hat + B_hat (A_hat + delta I)^{-1} b_hat (Remark 2)."""
    stats = compute_batch_stats(batch, baseline_l=baseline_l, baseline_f=baseline_f)
    mat = stats.A_hat if curvature_mode == "hessian" else stats.F_hat
    d = mat.shape[0]
    reg_mat = mat + delta * jnp.eye(d, dtype=mat.dtype)
    # Use lstsq fallback when undamped A_hat is nearly singular at small sample sizes.
    u = jnp.linalg.lstsq(reg_mat, stats.b_hat, rcond=None)[0] if delta == 0.0 else jnp.linalg.solve(reg_mat, stats.b_hat)
    return stats.a_hat + stats.B_hat @ u


def spectral_filter_value(s: jax.Array | float, delta: float, rho: float) -> jax.Array:
    """Theorem 5 quadratic spectral filter f_rho(s) = 1/(s+delta) + rho*delta/(s+delta)^2."""
    s_arr = jnp.asarray(s, dtype=jnp.float64)
    return 1.0 / (s_arr + delta) + rho * delta / ((s_arr + delta) ** 2)


def theoretical_conditional_bias(
    truth: GroundTruth,
    u: jax.Array,
    W: jax.Array,
    rho: float,
) -> jax.Array:
    """Theorem 3 exact conditional bias: (1 - rho) B e_u - rho E_W A e_u."""
    e_u = u - truth.u_star
    w_star = jnp.linalg.solve(truth.A, truth.B.T).T
    e_w = W - w_star
    return (1.0 - rho) * (truth.B @ e_u) - rho * (e_w @ (truth.A @ e_u))


def ghe_eval_influence_vectors(
    pilot: TrajectoryScores,
    eval_batch: TrajectoryScores,
    rho: float | jax.Array = 1.0,
    delta: float = 0.1,
    pilot_mode: CurvatureMode = "hessian",
    eval_mode: CurvatureMode = "hessian",
    rescale_pilot: bool = False,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return per-trajectory evaluation influence vectors Z_i whose mean equals g_hat_rho.

    For fixed pilot (u, W), each eval trajectory i contributes:
      Z_i = (a_i + B_i u) + rho * W (b_i - A_i u)
    so mean(Z) == g_hat_rho and sample covariance Cov(Z) / n gives the Theorem 10
    asymptotic normal covariance estimate for confidence intervals.
    Returns (g_hat, sample_cov_of_mean, cg_indefinite).
    """
    dtype = pilot.r_l.dtype
    pilot_stats = compute_batch_stats(pilot, baseline_l=baseline_l, baseline_f=baseline_f)
    gamma = _compute_pilot_scale(
        pilot=pilot,
        pilot_stats=pilot_stats,
        pilot_mode=pilot_mode,
        delta=delta,
        rescale_pilot=rescale_pilot,
        baseline_f=baseline_f,
    )

    def pilot_op(v: jax.Array) -> jax.Array:
        return gamma * matrix_free_mvp(pilot, v, mode=pilot_mode, baseline_f=baseline_f) + delta * v

    u, indef_u = cg_solve(pilot_op, pilot_stats.b_hat)

    # Solve W^T = (gamma A_tilde + delta I)^{-1} B_tilde^T column-by-column via CG
    def solve_col(col: jax.Array) -> tuple[jax.Array, jax.Array]:
        return cg_solve(pilot_op, col)

    w_t, indef_cols = jax.vmap(solve_col, in_axes=1, out_axes=(1, 0))(pilot_stats.B_hat.T)
    w_mat = w_t.T  # (p, d)
    indef = indef_u | jnp.any(indef_cols)

    r_l = eval_batch.r_l - baseline_l
    r_f = eval_batch.r_f - baseline_f
    sf_u = jnp.einsum("nd,d->n", eval_batch.s_f, u)
    x0 = (r_l + r_f * sf_u)[:, None] * eval_batch.s_l  # (n, p)

    b_i = r_l[:, None] * eval_batch.s_f
    if eval_mode == "fisher":
        au_i = sf_u[:, None] * eval_batch.s_f
    else:
        kf_u = jnp.einsum("nij,j->ni", eval_batch.k_f, u)
        au_i = -r_f[:, None] * (sf_u[:, None] * eval_batch.s_f + kf_u)
    x1 = jnp.einsum("pd,nd->np", w_mat, b_i - au_i)

    rho_arr = jnp.asarray(rho, dtype=dtype)
    z_vec = x0 + rho_arr * x1  # (n, p)
    g_hat = jnp.mean(z_vec, axis=0)
    dz = z_vec - g_hat[None, :]
    n = eval_batch.r_l.shape[0]
    cov_z = (dz.T @ dz) / max(n - 1, 1)
    cov_mean = cov_z / n
    return g_hat, cov_mean, indef


def oracle_rho_and_mse(
    truth: GroundTruth,
    pilot: TrajectoryScores,
    large_eval_sample: TrajectoryScores,
    n_eval: int,
    delta: float = 0.1,
    pilot_mode: CurvatureMode = "hessian",
    eval_mode: CurvatureMode = "hessian",
    rescale_pilot: bool = False,
    baseline_l: float | jax.Array = 0.0,
    baseline_f: float | jax.Array = 0.0,
) -> tuple[float, float, float]:
    """Compute Theorem 8 closed-form oracle weight rho* in [0, 1] for a given pilot.

    Uses `large_eval_sample` to estimate population covariances (v00, v01, v11)
    of per-trajectory (X_0, X_1) accurately, combined with exact Theorem 3 bias
    from `truth`. Returns (rho_star, mse_at_rho_star, mse_at_rho_zero).
    """
    pilot_stats = compute_batch_stats(pilot, baseline_l=baseline_l, baseline_f=baseline_f)
    gamma = _compute_pilot_scale(
        pilot=pilot,
        pilot_stats=pilot_stats,
        pilot_mode=pilot_mode,
        delta=delta,
        rescale_pilot=rescale_pilot,
        baseline_f=baseline_f,
    )
    a_pilot = gamma * (pilot_stats.A_hat if pilot_mode == "hessian" else pilot_stats.F_hat)
    d = a_pilot.shape[0]
    m_mat = a_pilot + delta * jnp.eye(d, dtype=a_pilot.dtype)
    u = jnp.linalg.solve(m_mat, pilot_stats.b_hat)
    W = jnp.linalg.solve(m_mat, pilot_stats.B_hat.T).T

    # Exact conditional bias components: Bias(rho) = beta_0 + rho * beta_1
    e_u = u - truth.u_star
    beta_0 = truth.B @ e_u
    a_eval_pop = truth.A if eval_mode == "hessian" else truth.fisher
    beta_1 = W @ (truth.b - a_eval_pop @ u)

    # Population per-trajectory covariances v00, v01, v11 estimated on large_eval_sample
    r_l = large_eval_sample.r_l - baseline_l
    r_f = large_eval_sample.r_f - baseline_f
    sf_u = jnp.einsum("nd,d->n", large_eval_sample.s_f, u)
    x0 = (r_l + r_f * sf_u)[:, None] * large_eval_sample.s_l
    b_i = r_l[:, None] * large_eval_sample.s_f
    if eval_mode == "fisher":
        au_i = sf_u[:, None] * large_eval_sample.s_f
    else:
        kf_u = jnp.einsum("nij,j->ni", large_eval_sample.k_f, u)
        au_i = -r_f[:, None] * (sf_u[:, None] * large_eval_sample.s_f + kf_u)
    x1 = jnp.einsum("pd,nd->np", W, b_i - au_i)

    dx0 = x0 - jnp.mean(x0, axis=0, keepdims=True)
    dx1 = x1 - jnp.mean(x1, axis=0, keepdims=True)
    denom = max(large_eval_sample.batch_size - 1, 1)
    v00 = float(jnp.sum(dx0 * dx0) / denom)
    v01 = float(jnp.sum(dx0 * dx1) / denom)
    v11 = float(jnp.sum(dx1 * dx1) / denom)

    c0 = float(jnp.dot(beta_0, beta_0)) + v00 / n_eval
    c1 = float(jnp.dot(beta_0, beta_1)) + v01 / n_eval
    c2 = float(jnp.dot(beta_1, beta_1)) + v11 / n_eval

    rho_star = max(0.0, min(1.0, -c1 / max(c2, 1e-15)))
    mse_star = c0 + 2.0 * c1 * rho_star + c2 * (rho_star**2)
    return rho_star, mse_star, c0
