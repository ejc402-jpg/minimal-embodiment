"""Matrix-free Loaded DiCE HVP, Proposition 2 HVP, Fisher MVP, and pytree CG.

Addresses Paper Section 3.8: differentiating a first-order GAE surrogate twice drops
causal cross-step score products and biases A_hat u. Using Loaded DiCE with the
outer discount weight gamma**t:

    L_LDiCE(theta) = (1/N) sum_{i,t} gamma**t * [box(w_{i,t}) - box(w_{i,t} - l_{i,t})] * G_tilde_{i,t}

where w_{i,t} = sum_{k=0}^t lambda_h**(t-k) * l_{i,k} and G_tilde_{i,t} = G_{i,t} - V(s_{i,t}):
  - At lambda_h = 1.0, L_LDiCE telescopes exactly to the discounted DiCE return objective
    minus zero-expectation baseline terms, so -grad^2 L_LDiCE(theta) @ u is strictly
    unbiased for A u = -grad^2 J_F(theta) @ u for any discount gamma in (0, 1] and any
    frozen state-dependent critic V(s_t).
  - For lambda_h in (0, 1), smoothly trades long-lag Hessian variance against bias.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp


def magic_box(x: jax.Array) -> jax.Array:
    """DiCE magic-box operator: value 1 everywhere, exact derivatives to all orders."""
    return jnp.exp(x - jax.lax.stop_gradient(x))


def _pytree_dot(a: Any, b: Any) -> jax.Array:
    leaves_a, _ = jax.tree_util.tree_flatten(a)
    leaves_b, _ = jax.tree_util.tree_flatten(b)
    dtype = leaves_a[0].dtype
    return sum((jnp.sum(x * y) for x, y in zip(leaves_a, leaves_b, strict=True)), jnp.asarray(0.0, dtype=dtype))


def _pytree_add(a: Any, b: Any, scale_b: float | jax.Array = 1.0) -> Any:
    return jax.tree_util.tree_map(lambda x, y: x + scale_b * y, a, b)


def _pytree_scale(a: Any, scale: float | jax.Array) -> Any:
    return jax.tree_util.tree_map(lambda x: scale * x, a)


def _pytree_zeros_like(a: Any) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, a)


def pytree_l2_norm(a: Any) -> jax.Array:
    return jnp.sqrt(jnp.maximum(_pytree_dot(a, a), 1e-30))


def loaded_dice_loss(
    log_probs: jax.Array,
    centered_returns_to_go: jax.Array,
    gamma: float = 0.95,
    lambda_h: float = 1.0,
) -> jax.Array:
    """Discounted Loaded DiCE surrogate objective L_LDiCE (scalar).

    Args:
        log_probs: shape (N, H), per-step log pi_theta(a_{i,t} | s_{i,t}).
        centered_returns_to_go: shape (N, H), G_{i,t} - V(s_{i,t}) with frozen V.
        gamma: discount factor in (0, 1].
        lambda_h: Loaded DiCE causal decay in [0, 1] (1.0 = strictly unbiased).
    """
    dtype = log_probs.dtype
    horizon = log_probs.shape[1]
    lam = jnp.asarray(lambda_h, dtype=dtype)

    # w_{i,t} = lambda_h * w_{i,t-1} + l_{i,t}
    def scan_w(w_prev: jax.Array, l_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        w_t = lam * w_prev + l_t
        return w_t, w_t

    init_w = jnp.zeros((log_probs.shape[0],), dtype=dtype)
    _, w_seq_t = jax.lax.scan(scan_w, init_w, jnp.swapaxes(log_probs, 0, 1))  # (H, N)
    w_seq = jnp.swapaxes(w_seq_t, 0, 1)  # (N, H)

    weights = magic_box(w_seq) - magic_box(w_seq - log_probs)  # (N, H)
    discounts = jnp.power(jnp.asarray(gamma, dtype=dtype), jnp.arange(horizon, dtype=dtype))  # (H,)
    per_traj = jnp.sum(discounts[None, :] * weights * centered_returns_to_go, axis=1)
    return jnp.mean(per_traj)


def loaded_dice_hvp(
    log_probs_fn: Callable[[Any], jax.Array],
    theta: Any,
    centered_returns_to_go: jax.Array,
    vec: Any,
    gamma: float = 0.95,
    lambda_h: float = 1.0,
) -> Any:
    """Matrix-free return-Hessian product A_hat @ vec = -grad^2 L_LDiCE(theta) @ vec.

    Uses a single forward-over-reverse JVP of `jax.grad(L_LDiCE)` so no d x d
    Hessian matrix is ever formed.
    """
    def objective(th: Any) -> jax.Array:
        lp = log_probs_fn(th)
        return loaded_dice_loss(lp, centered_returns_to_go, gamma=gamma, lambda_h=lambda_h)

    grad_fn = jax.grad(objective)
    _, hvp_j_f = jax.jvp(grad_fn, (theta,), (vec,))
    # A = -grad^2 J_F
    return _pytree_scale(hvp_j_f, -1.0)


def exact_prop2_hvp(
    log_probs_fn: Callable[[Any], jax.Array],
    theta: Any,
    discounted_returns: jax.Array,
    vec: Any,
    baseline: float | jax.Array = 0.0,
) -> Any:
    """Matrix-free exact Proposition 2 trajectory HVP: -E[(R_F - c)(S_F (S_F^T u) + K_F u)].

    Used as an exact reference for unit-testing `loaded_dice_hvp(..., lambda_h=1.0)`.
    """
    r_centered = discounted_returns - baseline

    def sum_log_probs(th: Any) -> jax.Array:
        return jnp.sum(log_probs_fn(th), axis=1)  # (N,)

    # Compute per-trajectory directional derivative s_i^T u = jvp(sum_log_probs, theta, u)
    _, s_dot_u = jax.jvp(sum_log_probs, (theta,), (vec,))  # (N,)

    # Term 1: E[(R_F - c) (S_F^T u) S_F] = grad_theta [ mean(stop_grad((R_F - c) * s_dot_u) * ell_i) ]
    w1 = jax.lax.stop_gradient(r_centered * s_dot_u)
    term1 = jax.grad(lambda th: jnp.mean(w1 * sum_log_probs(th)))(theta)

    # Term 2: E[(R_F - c) K_F u] = jvp(grad_theta mean((R_F - c) * ell_i), theta, u)
    w2 = jax.lax.stop_gradient(r_centered)
    grad_weighted = jax.grad(lambda th: jnp.mean(w2 * sum_log_probs(th)))
    _, term2 = jax.jvp(grad_weighted, (theta,), (vec,))

    return _pytree_scale(_pytree_add(term1, term2, 1.0), -1.0)


def fisher_mvp(
    log_probs_fn: Callable[[Any], jax.Array],
    theta: Any,
    vec: Any,
) -> Any:
    """Matrix-free trajectory Fisher-vector product F_hat @ vec = E[S_F (S_F^T vec)].

    Guaranteed symmetric positive-semidefinite without forming a d x d matrix.
    """
    def sum_log_probs(th: Any) -> jax.Array:
        return jnp.sum(log_probs_fn(th), axis=1)  # (N,)

    _, s_dot_v = jax.jvp(sum_log_probs, (theta,), (vec,))  # (N,)
    weights = jax.lax.stop_gradient(s_dot_v)
    return jax.grad(lambda th: jnp.mean(weights * sum_log_probs(th)))(theta)


def cg_solve_pytree(
    matvec: Callable[[Any], Any],
    rhs: Any,
    maxiter: int = 25,
    tol: float = 1e-6,
) -> tuple[Any, jax.Array]:
    """Matrix-free Conjugate Gradient over arbitrary JAX pytrees with indefiniteness guard."""
    x0 = _pytree_zeros_like(rhs)
    r0 = rhs
    p0 = r0
    rs0 = _pytree_dot(r0, r0)
    dtype = rs0.dtype
    rhs_norm_sq = jnp.maximum(rs0, jnp.asarray(1e-30, dtype=dtype))
    tol_sq = jnp.asarray(tol**2, dtype=dtype) * rhs_norm_sq

    def body(
        carry: tuple[Any, Any, Any, jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[Any, Any, Any, jax.Array, jax.Array, jax.Array], None]:
        x, r, p, rs_old, done, indef = carry
        mp = matvec(p)
        p_mp = _pytree_dot(p, mp)

        already_converged = rs_old <= tol_sq
        bad_curv = (~already_converged) & (p_mp <= jnp.asarray(1e-12, dtype=dtype))
        should_stop = done | already_converged | bad_curv

        safe_denom = jnp.where(should_stop, jnp.asarray(1.0, dtype=dtype), p_mp)
        alpha = jnp.where(should_stop, jnp.asarray(0.0, dtype=dtype), rs_old / safe_denom)
        x_new = _pytree_add(x, p, alpha)
        r_new = _pytree_add(r, mp, -alpha)
        rs_new = _pytree_dot(r_new, r_new)
        beta = jnp.where(
            should_stop | (rs_old <= jnp.asarray(1e-30, dtype=dtype)),
            jnp.asarray(0.0, dtype=dtype),
            rs_new / jnp.maximum(rs_old, jnp.asarray(1e-30, dtype=dtype)),
        )
        p_new = jax.tree_util.tree_map(
            lambda rn, pn: jnp.where(should_stop, pn, rn + beta * pn),
            r_new,
            p,
        )
        return (
            x_new,
            r_new,
            p_new,
            jnp.where(should_stop, rs_old, rs_new),
            should_stop,
            indef | bad_curv,
        ), None

    init_carry = (x0, r0, p0, rs0, jnp.asarray(False), jnp.asarray(False))
    (x_final, _, _, _, _, indef), _ = jax.lax.scan(body, init_carry, None, length=maxiter)
    return x_final, indef
