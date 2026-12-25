"""Week 1 Gate: Analytical jax.grad vs. central finite differences (eps=1e-4)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from minimal_embodiment.algos.optimizers import (
    TWO_LINK_ACTION_DIM,
    TWO_LINK_OBS_DIM,
    make_rollout_loss,
    make_unrolled_bilevel_objective,
    sample_two_link_batch,
)
from minimal_embodiment.algos.policies import MLPPolicy
from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_BOUNDS,
    DEFAULT_TWO_LINK_PHI,
    build_two_link_base,
)


def central_finite_diff(
    fn: Callable[[jax.Array], jax.Array],
    z: jax.Array,
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute central finite-difference gradient of scalar fn(z) at z."""
    z_np = np.asarray(z, dtype=np.float64)
    grad_fd = np.zeros_like(z_np)
    for i in range(z_np.size):
        e_i = np.zeros_like(z_np)
        e_i[i] = eps
        f_plus = float(fn(jnp.asarray(z_np + e_i, dtype=z.dtype)))
        f_minus = float(fn(jnp.asarray(z_np - e_i, dtype=z.dtype)))
        grad_fd[i] = (f_plus - f_minus) / (2.0 * eps)
    return grad_fd


def compare_gradients(
    name: str,
    grad_ad: jax.Array,
    grad_fd: np.ndarray,
) -> tuple[float, float]:
    """Compute cosine similarity and max absolute error between AD and FD gradients."""
    ad_np = np.asarray(grad_ad, dtype=np.float64)
    fd_np = np.asarray(grad_fd, dtype=np.float64)
    denom = np.linalg.norm(ad_np) * np.linalg.norm(fd_np)
    cos_sim = float(np.dot(ad_np, fd_np) / denom) if denom > 0.0 else 0.0
    max_abs_err = float(np.max(np.abs(ad_np - fd_np)))

    print(f"=== {name} ===")
    print(f"  jax.grad:     {np.array2string(ad_np, precision=6, suppress_small=False)}")
    print(f"  finite diff:  {np.array2string(fd_np, precision=6, suppress_small=False)}")
    print(f"  cosine sim:   {cos_sim:.8f}")
    print(f"  max abs err:  {max_abs_err:.6e}")
    return cos_sim, max_abs_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MJX morphology and bilevel hypergradients.")
    parser.add_argument("--eps", type=float, default=1e-4, help="Central finite-difference step.")
    parser.add_argument("--horizon", type=int, default=20, help="Rollout horizon T.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size of targets.")
    parser.add_argument("--inner-steps", type=int, default=5, help="Unrolled inner SGD steps K.")
    parser.add_argument("--inner-lr", type=float, default=1e-2, help="Inner SGD learning rate.")
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed.")
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=0.999,
        help="Minimum required cosine similarity to pass the Week 1 gate.",
    )
    args = parser.parse_args()

    _, base_mjx_model, ids = build_two_link_base()
    bounds = DEFAULT_TWO_LINK_BOUNDS
    policy = MLPPolicy(action_dim=TWO_LINK_ACTION_DIM)

    key = jax.random.key(args.seed)
    k_pol, k_in, k_out = jax.random.split(key, 3)

    theta = policy.init(k_pol, jnp.zeros((TWO_LINK_OBS_DIM,), dtype=jnp.float64))
    z = bounds.encode(DEFAULT_TWO_LINK_PHI.astype(jnp.float64))
    in_targets, in_qpos = sample_two_link_batch(k_in, args.batch_size)
    out_targets, out_qpos = sample_two_link_batch(k_out, args.batch_size)

    loss_fn = make_rollout_loss(
        base_mjx_model=base_mjx_model,
        ids=ids,
        bounds=bounds,
        policy=policy,
        horizon=args.horizon,
    )

    # 1. Direct morphology gradient dL/dz
    direct_fn = jax.jit(lambda z_val: loss_fn(theta, z_val, out_targets, out_qpos))
    direct_grad_ad = jax.jit(jax.grad(lambda z_val: loss_fn(theta, z_val, out_targets, out_qpos)))(z)
    direct_grad_fd = central_finite_diff(direct_fn, z, eps=args.eps)
    direct_cos, _ = compare_gradients("Direct Morphology Gradient (dL/dz)", direct_grad_ad, direct_grad_fd)

    # 2. Unrolled K=5 bilevel hypergradient dF/dz
    unrolled_obj = make_unrolled_bilevel_objective(
        loss_fn=loss_fn,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        max_grad_norm=1.0,
    )

    def hyper_scalar(z_val: jax.Array) -> jax.Array:
        outer_loss, _ = unrolled_obj(theta, z_val, in_targets, in_qpos, out_targets, out_qpos)
        return outer_loss

    hyper_fn = jax.jit(hyper_scalar)
    hyper_grad_ad = jax.jit(jax.grad(hyper_scalar))(z)
    hyper_grad_fd = central_finite_diff(hyper_fn, z, eps=args.eps)
    hyper_cos, _ = compare_gradients(
        f"Unrolled K={args.inner_steps} Bilevel Hypergradient (dF/dz)",
        hyper_grad_ad,
        hyper_grad_fd,
    )

    passed = (direct_cos > args.min_cosine) and (hyper_cos > args.min_cosine)
    status = "PASS" if passed else "FAIL"
    print(f"\nWeek 1 Gradient Gate ({status}): threshold cosine > {args.min_cosine}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
