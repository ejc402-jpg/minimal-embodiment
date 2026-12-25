"""Differentiable MJX rollouts and co-design optimizers (Joint, Unrolled Bilevel, CMA-ES)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from evosax.algorithms import CMA_ES
from mujoco import mjx

from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_DENSITY,
    Bounds,
    TwoLinkIds,
    apply_two_link_morphology,
)

TWO_LINK_OBS_DIM: int = 10
TWO_LINK_ACTION_DIM: int = 2


def sample_two_link_batch(
    key: jax.Array,
    batch_size: int,
    radius_range: tuple[float, float] = (0.35, 1.05),
    angle_range: tuple[float, float] = (-2.2, 2.2),
    init_qpos_std: float = 0.2,
) -> tuple[jax.Array, jax.Array]:
    """Sample randomized 2D reaching targets (x, z) and initial joint angles (q1, q2)."""
    k_r, k_a, k_q = jax.random.split(key, 3)
    radii = jax.random.uniform(
        k_r, (batch_size,), minval=radius_range[0], maxval=radius_range[1]
    )
    angles = jax.random.uniform(
        k_a, (batch_size,), minval=angle_range[0], maxval=angle_range[1]
    )
    # Arm hangs along -z when q = 0; angle=0 corresponds to (0, -R).
    target_x = radii * jnp.sin(angles)
    target_z = -radii * jnp.cos(angles)
    targets = jnp.stack([target_x, target_z], axis=-1)
    init_qpos = init_qpos_std * jax.random.normal(k_q, (batch_size, 2))
    return targets, init_qpos


def _two_link_obs(
    data: mjx.Data,
    target_xz: jax.Array,
    ids: TwoLinkIds,
) -> jax.Array:
    ee_xz = jnp.stack(
        [data.site_xpos[ids.ee_site_id, 0], data.site_xpos[ids.ee_site_id, 2]]
    )
    err = target_xz - ee_xz
    return jnp.concatenate([data.qpos, data.qvel, ee_xz, target_xz, err], axis=-1)


def _pytree_l2_norm(tree: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(tree)
    sq_sum = sum((jnp.sum(jnp.square(leaf)) for leaf in leaves), jnp.asarray(0.0))
    return jnp.sqrt(sq_sum + 1e-12)


def clip_pytree_grads(grads: Any, max_norm: float) -> Any:
    """Smooth global-norm gradient clipping compatible with higher-order jax.grad."""
    norm = _pytree_l2_norm(grads)
    scale = jnp.minimum(1.0, max_norm / norm)
    return jax.tree_util.tree_map(lambda g: g * scale, grads)


def make_rollout_loss(
    base_mjx_model: mjx.Model,
    ids: TwoLinkIds,
    bounds: Bounds,
    policy: nn.Module,
    horizon: int = 40,
    ctrl_weight: float = 1e-3,
    terminal_weight: float = 2.0,
    mass_weight: float = 2e-2,
    density: float = DEFAULT_TWO_LINK_DENSITY,
    condition_on_phi: bool = False,
) -> Callable[[Any, jax.Array, jax.Array, jax.Array], jax.Array]:
    """Build a differentiable batched rollout loss L(theta, z, targets, init_qpos)."""

    def loss_fn(
        theta: Any,
        z: jax.Array,
        targets: jax.Array,
        init_qpos: jax.Array,
    ) -> jax.Array:
        phi = bounds.decode(z)
        mjx_model = apply_two_link_morphology(
            base_mjx_model, phi, ids, density=density
        )
        base_data = mjx.make_data(mjx_model)

        def rollout_single(target_xz: jax.Array, qpos0: jax.Array) -> jax.Array:
            data0 = base_data.replace(
                qpos=qpos0.astype(base_data.qpos.dtype),
                qvel=jnp.zeros_like(base_data.qvel),
                ctrl=jnp.zeros_like(base_data.ctrl),
            )
            data0 = mjx.forward(mjx_model, data0)

            def step_fn(data: mjx.Data, _: None) -> tuple[mjx.Data, jax.Array]:
                obs = _two_link_obs(data, target_xz, ids)
                if condition_on_phi:
                    ctrl = policy.apply(theta, obs, phi)
                else:
                    ctrl = policy.apply(theta, obs)
                data_next = mjx.step(mjx_model, data.replace(ctrl=ctrl))
                ee_next = jnp.stack(
                    [
                        data_next.site_xpos[ids.ee_site_id, 0],
                        data_next.site_xpos[ids.ee_site_id, 2],
                    ]
                )
                dist_sq = jnp.sum(jnp.square(ee_next - target_xz))
                ctrl_cost = ctrl_weight * jnp.sum(jnp.square(ctrl))
                return data_next, dist_sq + ctrl_cost

            data_final, step_costs = jax.lax.scan(
                step_fn, data0, None, length=horizon
            )
            ee_final = jnp.stack(
                [
                    data_final.site_xpos[ids.ee_site_id, 0],
                    data_final.site_xpos[ids.ee_site_id, 2],
                ]
            )
            terminal_cost = terminal_weight * jnp.sum(
                jnp.square(ee_final - target_xz)
            )
            return jnp.mean(step_costs) + terminal_cost

        batch_losses = jax.vmap(rollout_single)(targets, init_qpos)
        total_mass = (
            mjx_model.body_mass[ids.link1_body_id]
            + mjx_model.body_mass[ids.link2_body_id]
        )
        return jnp.mean(batch_losses) + mass_weight * total_mass

    return loss_fn


def rollout_trajectory(
    base_mjx_model: mjx.Model,
    ids: TwoLinkIds,
    phi: jax.Array,
    policy: nn.Module,
    theta: Any,
    target_xz: jax.Array,
    init_qpos: jax.Array,
    horizon: int = 40,
    density: float = DEFAULT_TWO_LINK_DENSITY,
    condition_on_phi: bool = False,
) -> jax.Array:
    """Roll out a single episode and return qpos trajectory of shape (horizon + 1, 2)."""
    mjx_model = apply_two_link_morphology(base_mjx_model, phi, ids, density=density)
    data0 = mjx.make_data(mjx_model)
    data0 = data0.replace(
        qpos=jnp.asarray(init_qpos, dtype=data0.qpos.dtype),
        qvel=jnp.zeros_like(data0.qvel),
        ctrl=jnp.zeros_like(data0.ctrl),
    )
    data0 = mjx.forward(mjx_model, data0)

    def step_fn(data: mjx.Data, _: None) -> tuple[mjx.Data, jax.Array]:
        obs = _two_link_obs(data, target_xz, ids)
        ctrl = (
            policy.apply(theta, obs, phi)
            if condition_on_phi
            else policy.apply(theta, obs)
        )
        data_next = mjx.step(mjx_model, data.replace(ctrl=ctrl))
        return data_next, data_next.qpos

    _, qpos_seq = jax.lax.scan(step_fn, data0, None, length=horizon)
    return jnp.concatenate([data0.qpos[None, :], qpos_seq], axis=0)


def make_joint_step(
    loss_fn: Callable[[Any, jax.Array, jax.Array, jax.Array], jax.Array],
    theta_tx: optax.GradientTransformation,
    z_tx: optax.GradientTransformation,
) -> Callable[
    [Any, jax.Array, optax.OptState, optax.OptState, jax.Array, jax.Array],
    tuple[Any, jax.Array, optax.OptState, optax.OptState, dict[str, jax.Array]],
]:
    """Approach A: JIT-compiled joint gradient step on (theta, z)."""

    @jax.jit
    def joint_step(
        theta: Any,
        z: jax.Array,
        theta_opt_state: optax.OptState,
        z_opt_state: optax.OptState,
        targets: jax.Array,
        init_qpos: jax.Array,
    ) -> tuple[
        Any, jax.Array, optax.OptState, optax.OptState, dict[str, jax.Array]
    ]:
        loss, (grad_theta, grad_z) = jax.value_and_grad(loss_fn, argnums=(0, 1))(
            theta, z, targets, init_qpos
        )
        theta_updates, theta_opt_state = theta_tx.update(
            grad_theta, theta_opt_state, theta
        )
        z_updates, z_opt_state = z_tx.update(grad_z, z_opt_state, z)
        theta = optax.apply_updates(theta, theta_updates)
        z = optax.apply_updates(z, z_updates)
        metrics = {
            "loss": loss,
            "grad_theta_norm": _pytree_l2_norm(grad_theta),
            "grad_z_norm": _pytree_l2_norm(grad_z),
        }
        return theta, z, theta_opt_state, z_opt_state, metrics

    return joint_step


def make_unrolled_bilevel_objective(
    loss_fn: Callable[[Any, jax.Array, jax.Array, jax.Array], jax.Array],
    inner_steps: int = 5,
    inner_lr: float = 1e-2,
    max_grad_norm: float = 1.0,
) -> Callable[
    [Any, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, tuple[Any, jax.Array]],
]:
    """Construct unrolled bilevel objective F(z) = L_out(theta_K(z), z) via K inner SGD steps."""

    def unrolled_loss(
        theta_init: Any,
        z: jax.Array,
        inner_targets: jax.Array,
        inner_init_qpos: jax.Array,
        outer_targets: jax.Array,
        outer_init_qpos: jax.Array,
    ) -> tuple[jax.Array, tuple[Any, jax.Array]]:
        def inner_step(theta: Any, _: None) -> tuple[Any, jax.Array]:
            inner_loss, grad_theta = jax.value_and_grad(loss_fn, argnums=0)(
                theta, z, inner_targets, inner_init_qpos
            )
            grad_theta = clip_pytree_grads(grad_theta, max_grad_norm)
            theta_next = jax.tree_util.tree_map(
                lambda p, g: p - inner_lr * g, theta, grad_theta
            )
            return theta_next, inner_loss

        theta_k, inner_losses = jax.lax.scan(
            inner_step, theta_init, None, length=inner_steps
        )
        outer_loss = loss_fn(theta_k, z, outer_targets, outer_init_qpos)
        return outer_loss, (theta_k, inner_losses)

    return unrolled_loss


def make_unrolled_bilevel_step(
    loss_fn: Callable[[Any, jax.Array, jax.Array, jax.Array], jax.Array],
    z_tx: optax.GradientTransformation,
    inner_steps: int = 5,
    inner_lr: float = 1e-2,
    max_grad_norm: float = 1.0,
    warm_start: bool = True,
) -> Callable[
    [Any, jax.Array, optax.OptState, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[Any, jax.Array, optax.OptState, dict[str, jax.Array]],
]:
    """Approach C: JIT-compiled outer step differentiating through K clipped inner SGD updates."""
    unrolled_loss = make_unrolled_bilevel_objective(
        loss_fn,
        inner_steps=inner_steps,
        inner_lr=inner_lr,
        max_grad_norm=max_grad_norm,
    )
    value_and_grad_fn = jax.value_and_grad(unrolled_loss, argnums=1, has_aux=True)

    @jax.jit
    def bilevel_step(
        theta_init: Any,
        z: jax.Array,
        z_opt_state: optax.OptState,
        inner_targets: jax.Array,
        inner_init_qpos: jax.Array,
        outer_targets: jax.Array,
        outer_init_qpos: jax.Array,
    ) -> tuple[Any, jax.Array, optax.OptState, dict[str, jax.Array]]:
        (outer_loss, (theta_k, inner_losses)), grad_z = value_and_grad_fn(
            theta_init,
            z,
            inner_targets,
            inner_init_qpos,
            outer_targets,
            outer_init_qpos,
        )
        z_updates, z_opt_state = z_tx.update(grad_z, z_opt_state, z)
        z_next = optax.apply_updates(z, z_updates)
        theta_next = theta_k if warm_start else theta_init
        metrics = {
            "loss": outer_loss,
            "inner_loss_start": inner_losses[0],
            "inner_loss_end": inner_losses[-1],
            "grad_z_norm": _pytree_l2_norm(grad_z),
        }
        return theta_next, z_next, z_opt_state, metrics

    return bilevel_step


def run_cma_es_baseline(
    loss_fn: Callable[[Any, jax.Array, jax.Array, jax.Array], jax.Array],
    theta_init: Any,
    z_init: jax.Array,
    bounds: Bounds,
    outer_steps: int = 20,
    inner_steps: int = 5,
    inner_lr: float = 1e-2,
    max_grad_norm: float = 1.0,
    population_size: int = 8,
    init_std: float = 0.5,
    batch_size: int = 16,
    seed: int = 0,
    snapshot_steps: set[int] | None = None,
    snapshots_out: list[tuple[int, Any, Any, float]] | None = None,
) -> tuple[jax.Array, Any, list[dict[str, float]]]:
    """Derivative-free morphology baseline using evosax.algorithms.CMA_ES."""
    unrolled_obj = make_unrolled_bilevel_objective(
        loss_fn,
        inner_steps=inner_steps,
        inner_lr=inner_lr,
        max_grad_norm=max_grad_norm,
    )

    @jax.jit
    def eval_candidate(
        theta0: Any,
        z_cand: jax.Array,
        in_targets: jax.Array,
        in_qpos: jax.Array,
        out_targets: jax.Array,
        out_qpos: jax.Array,
    ) -> tuple[jax.Array, Any]:
        outer_loss, (theta_k, _) = unrolled_obj(
            theta0, z_cand, in_targets, in_qpos, out_targets, out_qpos
        )
        return outer_loss, theta_k

    @jax.jit
    def eval_population(
        theta0: Any,
        z_pop: jax.Array,
        in_targets: jax.Array,
        in_qpos: jax.Array,
        out_targets: jax.Array,
        out_qpos: jax.Array,
    ) -> tuple[jax.Array, Any]:
        return jax.vmap(
            lambda z_c: eval_candidate(
                theta0, z_c, in_targets, in_qpos, out_targets, out_qpos
            )
        )(z_pop)

    es = CMA_ES(population_size=population_size, solution=z_init)
    es_params = es.default_params.replace(std_init=jnp.asarray(init_std, dtype=z_init.dtype))

    key = jax.random.key(seed)
    key, init_key = jax.random.split(key)
    es_state = es.init(init_key, z_init, es_params)

    best_z = z_init
    best_theta = theta_init
    best_loss = float("inf")
    history: list[dict[str, float]] = []

    for step in range(outer_steps):
        key, ask_key, tell_key, in_key, out_key = jax.random.split(key, 5)
        in_targets, in_qpos = sample_two_link_batch(in_key, batch_size)
        out_targets, out_qpos = sample_two_link_batch(out_key, batch_size)

        z_pop, es_state = es.ask(ask_key, es_state, es_params)
        losses, thetas_k = eval_population(
            theta_init, z_pop, in_targets, in_qpos, out_targets, out_qpos
        )
        es_state, _ = es.tell(tell_key, z_pop, losses, es_state, es_params)

        best_idx = int(jnp.argmin(losses))
        gen_best_loss = float(losses[best_idx])
        gen_mean_loss = float(jnp.mean(losses))
        gen_best_z = z_pop[best_idx]
        gen_best_theta = jax.tree_util.tree_map(
            lambda x, idx=best_idx: x[idx], thetas_k
        )

        if gen_best_loss < best_loss:
            best_loss = gen_best_loss
            best_z = gen_best_z
            best_theta = gen_best_theta

        if (
            snapshots_out is not None
            and snapshot_steps is not None
            and step in snapshot_steps
        ):
            gen_best_phi = bounds.decode(gen_best_z)
            snapshots_out.append((step, gen_best_phi, gen_best_theta, gen_best_loss))

        phi_mean = bounds.decode(es_state.mean)
        history.append(
            {
                "step": float(step),
                "loss": gen_best_loss,
                "mean_loss": gen_mean_loss,
                "best_loss": best_loss,
                "l1": float(phi_mean[0]),
                "l2": float(phi_mean[1]),
                "r1": float(phi_mean[2]),
                "r2": float(phi_mean[3]),
            }
        )

    return best_z, best_theta, history
