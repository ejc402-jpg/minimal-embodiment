"""Unit tests for morphology parameterizations, rigid-body inertia, policies, and MJX gradients."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from minimal_embodiment.algos.optimizers import (
    TWO_LINK_ACTION_DIM,
    TWO_LINK_OBS_DIM,
    make_rollout_loss,
    make_unrolled_bilevel_objective,
    sample_two_link_batch,
)
from minimal_embodiment.algos.policies import (
    HypernetPolicy,
    MLPPolicy,
    MorphConditionedPolicy,
)
from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_BOUNDS,
    DEFAULT_TWO_LINK_DENSITY,
    DEFAULT_TWO_LINK_PHI,
    Bounds,
    apply_two_link_morphology,
    build_two_link_base,
    cylinder_mass_and_inertia,
)


def test_bounds_encode_decode_roundtrip() -> None:
    bounds = Bounds(
        low=jnp.array([0.1, 0.2, 0.01, 0.02], dtype=jnp.float32),
        high=jnp.array([0.9, 1.2, 0.08, 0.10], dtype=jnp.float32),
    )
    phi = jnp.array([0.25, 0.75, 0.03, 0.06], dtype=jnp.float32)
    z = bounds.encode(phi)
    phi_recovered = bounds.decode(z)

    np.testing.assert_allclose(np.asarray(phi_recovered), np.asarray(phi), rtol=1e-5, atol=1e-6)
    assert jnp.all(phi_recovered > bounds.low)
    assert jnp.all(phi_recovered < bounds.high)

    # Extreme unconstrained logits must still map strictly within (low, high).
    phi_ext = bounds.decode(jnp.array([-20.0, 20.0, -10.0, 10.0], dtype=jnp.float32))
    assert jnp.all(phi_ext >= bounds.low)
    assert jnp.all(phi_ext <= bounds.high)


def test_bounds_validation() -> None:
    with pytest.raises(ValueError, match="low < high"):
        Bounds(low=jnp.array([1.0, 0.2]), high=jnp.array([0.5, 0.5]))

    with pytest.raises(ValueError, match="shape mismatch"):
        Bounds(low=jnp.array([0.1, 0.2]), high=jnp.array([0.5]))


def test_cylinder_mass_and_inertia_positivity_and_formula() -> None:
    length = 0.6
    radius = 0.04
    density = 1000.0
    mass, inertia = cylinder_mass_and_inertia(length, radius, density)

    expected_mass = density * math.pi * (radius**2) * length
    expected_perp = (1.0 / 12.0) * expected_mass * (3.0 * (radius**2) + (length**2))
    expected_axis = 0.5 * expected_mass * (radius**2)

    assert float(mass) > 0.0
    assert jnp.all(inertia > 0.0)
    np.testing.assert_allclose(float(mass), expected_mass, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(inertia),
        np.array([expected_perp, expected_perp, expected_axis]),
        rtol=1e-6,
    )


def test_apply_two_link_morphology_updates_all_fields() -> None:
    _, base_mjx, ids = build_two_link_base()
    phi = jnp.array([0.62, 0.38, 0.04, 0.025], dtype=jnp.float32)
    updated = apply_two_link_morphology(base_mjx, phi, ids, density=DEFAULT_TWO_LINK_DENSITY)

    m1, i1 = cylinder_mass_and_inertia(0.62, 0.04, DEFAULT_TWO_LINK_DENSITY)
    m2, i2 = cylinder_mass_and_inertia(0.38, 0.025, DEFAULT_TWO_LINK_DENSITY)

    np.testing.assert_allclose(np.asarray(updated.body_pos[ids.link2_body_id]), [0.0, 0.0, -0.62], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.body_ipos[ids.link1_body_id]), [0.0, 0.0, -0.31], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.body_ipos[ids.link2_body_id]), [0.0, 0.0, -0.19], rtol=1e-6)
    np.testing.assert_allclose(float(updated.body_mass[ids.link1_body_id]), float(m1), rtol=1e-6)
    np.testing.assert_allclose(float(updated.body_mass[ids.link2_body_id]), float(m2), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.body_inertia[ids.link1_body_id]), np.asarray(i1), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.body_inertia[ids.link2_body_id]), np.asarray(i2), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.geom_pos[ids.link1_geom_id]), [0.0, 0.0, -0.31], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.geom_pos[ids.link2_geom_id]), [0.0, 0.0, -0.19], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.geom_size[ids.link1_geom_id]), [0.04, 0.31, 0.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.geom_size[ids.link2_geom_id]), [0.025, 0.19, 0.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.site_pos[ids.ee_site_id]), [0.0, 0.0, -0.38], rtol=1e-6)


def test_policies_output_shapes_and_bounds() -> None:
    key = jax.random.key(42)
    obs = jnp.ones((TWO_LINK_OBS_DIM,), dtype=jnp.float32) * 0.25
    obs_batch = jnp.ones((5, TWO_LINK_OBS_DIM), dtype=jnp.float32) * 0.25
    phi = DEFAULT_TWO_LINK_PHI

    mlp = MLPPolicy(action_dim=TWO_LINK_ACTION_DIM)
    mlp_params = mlp.init(key, obs)
    act_mlp = mlp.apply(mlp_params, obs_batch)
    assert act_mlp.shape == (5, TWO_LINK_ACTION_DIM)
    assert jnp.all(jnp.abs(act_mlp) <= 1.0)

    mc = MorphConditionedPolicy(action_dim=TWO_LINK_ACTION_DIM)
    mc_params = mc.init(key, obs, phi)
    act_mc = mc.apply(mc_params, obs_batch, phi)
    assert act_mc.shape == (5, TWO_LINK_ACTION_DIM)
    assert jnp.all(jnp.abs(act_mc) <= 1.0)

    hyper = HypernetPolicy(action_dim=TWO_LINK_ACTION_DIM)
    hyper_params = hyper.init(key, obs, phi)
    act_hyper = hyper.apply(hyper_params, obs_batch, phi)
    assert act_hyper.shape == (5, TWO_LINK_ACTION_DIM)
    assert jnp.all(jnp.abs(act_hyper) <= 1.0)


def test_finite_direct_and_bilevel_gradients() -> None:
    _, base_mjx, ids = build_two_link_base()
    bounds = DEFAULT_TWO_LINK_BOUNDS
    policy = MLPPolicy(action_dim=TWO_LINK_ACTION_DIM)

    key = jax.random.key(7)
    k_pol, k_in, k_out = jax.random.split(key, 3)
    theta = policy.init(k_pol, jnp.zeros((TWO_LINK_OBS_DIM,), dtype=jnp.float32))
    z = bounds.encode(DEFAULT_TWO_LINK_PHI)
    in_targets, in_qpos = sample_two_link_batch(k_in, batch_size=2)
    out_targets, out_qpos = sample_two_link_batch(k_out, batch_size=2)

    loss_fn = make_rollout_loss(
        base_mjx_model=base_mjx,
        ids=ids,
        bounds=bounds,
        policy=policy,
        horizon=10,
    )

    loss_val, (grad_theta, grad_z) = jax.value_and_grad(loss_fn, argnums=(0, 1))(
        theta, z, out_targets, out_qpos
    )
    assert jnp.isfinite(loss_val)
    assert jnp.all(jnp.isfinite(grad_z))
    assert float(jnp.linalg.norm(grad_z)) > 0.0
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree_util.tree_leaves(grad_theta)
    )

    unrolled = make_unrolled_bilevel_objective(loss_fn, inner_steps=2, inner_lr=1e-2)
    (bilevel_loss, _), hypergrad_z = jax.value_and_grad(
        unrolled, argnums=1, has_aux=True
    )(theta, z, in_targets, in_qpos, out_targets, out_qpos)
    assert jnp.isfinite(bilevel_loss)
    assert jnp.all(jnp.isfinite(hypergrad_z))
    assert float(jnp.linalg.norm(hypergrad_z)) > 0.0
