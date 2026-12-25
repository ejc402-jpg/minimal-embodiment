"""Vectorized stochastic two-link MJX rollouts with misaligned leader/follower returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from mujoco import mjx

from minimal_embodiment.algos.optimizers import _two_link_obs, sample_two_link_batch
from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_DENSITY,
    Bounds,
    TwoLinkIds,
    apply_two_link_morphology,
)
from minimal_embodiment.stackelberg.policies import (
    DualCritic,
    GaussianFollowerPolicy,
    GaussianLeaderPolicy,
    LeaderParams,
)


@dataclass(frozen=True)
class TwoLinkStackelbergConfig:
    """Environment & misaligned reward config for two-link Stackelberg PPO."""

    horizon: int = 30
    gamma: float = 0.95
    gae_lambda: float = 0.95
    # Follower reward: tracking + tiny stabilization ctrl cost
    follower_ctrl_weight: float = 1e-3
    terminal_weight: float = 2.0
    # Leader misalignment (Remark 1): subtracts morphology mass AND extra control energy
    # so R_L != R_F and b = grad_theta J_L != 0 at theta*(phi).
    leader_mass_weight: float = 0.25
    leader_extra_ctrl_weight: float = 0.08
    density: float = DEFAULT_TWO_LINK_DENSITY


class RolloutBatch(NamedTuple):
    """Collected batch of N phase-separated trajectories (tau_L, tau_F)."""

    z_samples: jax.Array  # (N, p)
    obs: jax.Array  # (N, H, obs_dim)
    actions: jax.Array  # (N, H, action_dim)
    old_log_probs: jax.Array  # (N, H)
    r_f: jax.Array  # (N, H) step follower rewards
    r_l: jax.Array  # (N, H) step leader rewards (includes mass cost at t=0)
    v_f: jax.Array  # (N, H) frozen critic V^F(s_t)
    v_l: jax.Array  # (N, H) frozen critic V^L(s_t)
    g_f: jax.Array  # (N, H) discounted follower return-to-go G^F_t
    g_l: jax.Array  # (N, H) discounted leader return-to-go G^L_t
    adv_f: jax.Array  # (N, H) follower GAE advantages (for PPO)
    adv_l: jax.Array  # (N, H) leader GAE advantages
    ret_f: jax.Array  # (N,) total discounted episode follower return
    ret_l: jax.Array  # (N,) total discounted episode leader return
    mass: jax.Array  # (N,)
    ctrl_energy: jax.Array  # (N,)

    @property
    def batch_size(self) -> int:
        return int(self.z_samples.shape[0])


def slice_rollout_batch(batch: RolloutBatch, start: int, end: int) -> RolloutBatch:
    return RolloutBatch(*(field[start:end] for field in batch))


def _discounted_returns_and_gae(
    rewards: jax.Array,
    values: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact discounted returns-to-go G_t and finite-horizon GAE A_t."""
    dtype = rewards.dtype
    g_arr = jnp.asarray(gamma, dtype=dtype)
    gl_arr = jnp.asarray(gamma * gae_lambda, dtype=dtype)

    # Next-step values with terminal V_H = 0
    next_values = jnp.concatenate([values[:, 1:], jnp.zeros_like(values[:, :1])], axis=1)
    deltas = rewards + g_arr * next_values - values

    def rev_scan(carry: tuple[jax.Array, jax.Array], inputs: tuple[jax.Array, jax.Array]) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        g_next, adv_next = carry
        r_t, delta_t = inputs
        g_t = r_t + g_arr * g_next
        adv_t = delta_t + gl_arr * adv_next
        return (g_t, adv_t), (g_t, adv_t)

    init_carry = (jnp.zeros((rewards.shape[0],), dtype=dtype), jnp.zeros((rewards.shape[0],), dtype=dtype))
    _, (g_rev, adv_rev) = jax.lax.scan(
        rev_scan,
        init_carry,
        (jnp.swapaxes(rewards, 0, 1), jnp.swapaxes(deltas, 0, 1)),
        reverse=True,
    )
    return jnp.swapaxes(g_rev, 0, 1), jnp.swapaxes(adv_rev, 0, 1)


def collect_two_link_rollouts(
    key: jax.Array,
    base_mjx_model: mjx.Model,
    ids: TwoLinkIds,
    bounds: Bounds,
    leader_policy: GaussianLeaderPolicy,
    leader_params: LeaderParams,
    follower_policy: GaussianFollowerPolicy,
    follower_params: Any,
    critic: DualCritic,
    critic_params: Any,
    num_trajectories: int,
    config: TwoLinkStackelbergConfig,
    fixed_z: jax.Array | None = None,
) -> RolloutBatch:
    """Collect N parallel stochastic two-link episodes using frozen critic parameters."""
    k_z, k_batch, k_act = jax.random.split(key, 3)
    if fixed_z is None:
        z_samples = leader_policy.sample(k_z, leader_params, num_trajectories)
    else:
        z_samples = jnp.broadcast_to(jnp.asarray(fixed_z, dtype=jnp.float32)[None, :], (num_trajectories, bounds.low.shape[0]))

    targets, init_qpos = sample_two_link_batch(k_batch, num_trajectories)
    step_keys = jax.random.split(k_act, num_trajectories * config.horizon).reshape(
        (num_trajectories, config.horizon)
    )

    def rollout_one(
        z: jax.Array,
        target_xz: jax.Array,
        qpos0: jax.Array,
        ep_keys: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        phi = bounds.decode(z)
        mjx_model = apply_two_link_morphology(base_mjx_model, phi, ids, density=config.density)
        data0 = mjx.make_data(mjx_model)
        data0 = data0.replace(
            qpos=qpos0.astype(data0.qpos.dtype),
            qvel=jnp.zeros_like(data0.qvel),
            ctrl=jnp.zeros_like(data0.ctrl),
        )
        data0 = mjx.forward(mjx_model, data0)
        total_mass = mjx_model.body_mass[ids.link1_body_id] + mjx_model.body_mass[ids.link2_body_id]

        def step_fn(data: mjx.Data, k_t: jax.Array) -> tuple[mjx.Data, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
            obs = _two_link_obs(data, target_xz, ids)
            mean, log_std = follower_policy.apply(follower_params, obs)
            action, lp = GaussianFollowerPolicy.sample_action(k_t, mean, log_std)
            v_f, v_l = critic.apply(critic_params, obs)

            # Motor actuator has ctrllimited="true" ctrlrange="-1 1" in TWO_LINK_XML.
            data_next = mjx.step(mjx_model, data.replace(ctrl=action))
            ee_next = jnp.stack([data_next.site_xpos[ids.ee_site_id, 0], data_next.site_xpos[ids.ee_site_id, 2]])
            dist_sq = jnp.sum(jnp.square(ee_next - target_xz))
            act_sq = jnp.sum(jnp.square(action))
            rf_t = -dist_sq - config.follower_ctrl_weight * act_sq
            rl_t = rf_t - config.leader_extra_ctrl_weight * act_sq
            return data_next, (obs, action, lp, rf_t, rl_t, jnp.stack([v_f, v_l, act_sq]))

        data_final, traj = jax.lax.scan(step_fn, data0, ep_keys)
        obs_seq, act_seq, lp_seq, rf_seq, rl_seq, aux_seq = traj

        # Add terminal tracking penalty at final step H-1
        ee_final = jnp.stack([data_final.site_xpos[ids.ee_site_id, 0], data_final.site_xpos[ids.ee_site_id, 2]])
        term_pen = config.terminal_weight * jnp.sum(jnp.square(ee_final - target_xz))
        rf_seq = rf_seq.at[-1].add(-term_pen)
        rl_seq = rl_seq.at[-1].add(-term_pen)
        # Subtract morphology mass cost at t=0 (undiscounted phase-1 design cost)
        rl_seq = rl_seq.at[0].add(-config.leader_mass_weight * total_mass)

        vf_seq = aux_seq[:, 0]
        vl_seq = aux_seq[:, 1]
        ctrl_energy = jnp.mean(aux_seq[:, 2])
        return obs_seq, act_seq, lp_seq, rf_seq, rl_seq, vf_seq, vl_seq, jnp.stack([total_mass, ctrl_energy])

    obs, actions, old_lp, r_f, r_l, v_f, v_l, ep_aux = jax.vmap(rollout_one)(
        z_samples, targets, init_qpos, step_keys
    )
    g_f, adv_f = _discounted_returns_and_gae(r_f, v_f, config.gamma, config.gae_lambda)
    g_l, adv_l = _discounted_returns_and_gae(r_l, v_l, config.gamma, config.gae_lambda)
    return RolloutBatch(
        z_samples=z_samples,
        obs=obs,
        actions=actions,
        old_log_probs=old_lp,
        r_f=r_f,
        r_l=r_l,
        v_f=v_f,
        v_l=v_l,
        g_f=g_f,
        g_l=g_l,
        adv_f=adv_f,
        adv_l=adv_l,
        ret_f=g_f[:, 0],
        ret_l=g_l[:, 0],
        mass=ep_aux[:, 0],
        ctrl_energy=ep_aux[:, 1],
    )
