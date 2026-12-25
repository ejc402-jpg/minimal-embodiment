"""Stochastic leader policy, stochastic follower policy, and separated dual critic."""

from __future__ import annotations

import math
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

LOG_2PI: float = math.log(2.0 * math.pi)


class LeaderParams(NamedTuple):
    """Diagonal Gaussian leader policy parameters over unconstrained morphology logits z."""

    mean: jax.Array  # (p,)
    log_std: jax.Array  # (p,)


class GaussianLeaderPolicy:
    """Stochastic Gaussian leader pi_phi^L(z) = N(mean, diag(std^2))."""

    def __init__(
        self,
        dim: int,
        min_log_std: float = -3.0,
        max_log_std: float = 0.0,
    ) -> None:
        self.dim = dim
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

    def init(self, mean_init: jax.Array, init_std: float = 0.25) -> LeaderParams:
        mean = jnp.asarray(mean_init, dtype=jnp.float32)
        log_std = jnp.full((self.dim,), math.log(init_std), dtype=mean.dtype)
        return LeaderParams(mean=mean, log_std=log_std)

    def clip_params(self, params: LeaderParams) -> LeaderParams:
        return LeaderParams(
            mean=jnp.clip(params.mean, -4.0, 4.0),
            log_std=jnp.clip(params.log_std, self.min_log_std, self.max_log_std),
        )

    def sample(self, key: jax.Array, params: LeaderParams, batch_size: int) -> jax.Array:
        std = jnp.exp(jnp.clip(params.log_std, self.min_log_std, self.max_log_std))
        eps = jax.random.normal(key, (batch_size, self.dim), dtype=params.mean.dtype)
        return params.mean[None, :] + eps * std[None, :]

    def log_prob(self, params: LeaderParams, z: jax.Array) -> jax.Array:
        """Per-sample log pi_phi^L(z), shape (N,)."""
        log_std = jnp.clip(params.log_std, self.min_log_std, self.max_log_std)
        var = jnp.exp(2.0 * log_std)
        diff = z - params.mean[None, :]
        return -0.5 * jnp.sum((diff**2) / var[None, :] + 2.0 * log_std[None, :] + LOG_2PI, axis=-1)

    def score(self, params: LeaderParams, z: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Exact per-sample score (grad_mean log pi^L, grad_log_std log pi^L), each (N, p)."""
        log_std = jnp.clip(params.log_std, self.min_log_std, self.max_log_std)
        var = jnp.exp(2.0 * log_std)
        diff = z - params.mean[None, :]
        s_mean = diff / var[None, :]
        # Zero log_std score when clamped at boundary
        in_bounds = (params.log_std > self.min_log_std) & (params.log_std < self.max_log_std)
        s_log_std = jnp.where(in_bounds[None, :], (diff**2) / var[None, :] - 1.0, 0.0)
        return s_mean, s_log_std


class GaussianFollowerPolicy(nn.Module):
    """Stochastic Gaussian MLP follower pi_theta^F(a | s) = N(mu_theta(s), diag(std^2))."""

    action_dim: int
    hidden_dims: tuple[int, ...] = (64, 64)
    init_log_std: float = -0.7
    min_log_std: float = -2.5
    max_log_std: float = 0.5

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = obs
        for width in self.hidden_dims:
            x = jnp.tanh(nn.Dense(width)(x))
        mean = jnp.tanh(nn.Dense(self.action_dim)(x))
        log_std = self.param(
            "log_std",
            nn.initializers.constant(self.init_log_std),
            (self.action_dim,),
        )
        log_std = jnp.clip(log_std, self.min_log_std, self.max_log_std)
        return mean, log_std

    @staticmethod
    def sample_action(
        key: jax.Array,
        mean: jax.Array,
        log_std: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        std = jnp.exp(log_std)
        action = mean + std * jax.random.normal(key, mean.shape, dtype=mean.dtype)
        lp = GaussianFollowerPolicy.log_prob_from_dist(mean, log_std, action)
        return action, lp

    @staticmethod
    def log_prob_from_dist(mean: jax.Array, log_std: jax.Array, action: jax.Array) -> jax.Array:
        var = jnp.exp(2.0 * log_std)
        return -0.5 * jnp.sum(((action - mean) ** 2) / var + 2.0 * log_std + LOG_2PI, axis=-1)

    @staticmethod
    def entropy_from_log_std(log_std: jax.Array) -> jax.Array:
        return jnp.sum(log_std + 0.5 * (1.0 + LOG_2PI), axis=-1)


class DualCritic(nn.Module):
    """Separated two-trunk value critic returning (V^F(s), V^L(s)).

    Keeping V^F and V^L completely separate prevents follower-critic gradients
    from contaminating leader-return value estimates (Alg. 1 Step 2).
    """

    hidden_dims: tuple[int, ...] = (64, 64)

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        xf = obs
        for i, width in enumerate(self.hidden_dims):
            xf = jnp.tanh(nn.Dense(width, name=f"vf_fc_{i}")(xf))
        v_f = nn.Dense(1, name="vf_out")(xf).squeeze(-1)

        xl = obs
        for i, width in enumerate(self.hidden_dims):
            xl = jnp.tanh(nn.Dense(width, name=f"vl_fc_{i}")(xl))
        v_l = nn.Dense(1, name="vl_out")(xl).squeeze(-1)
        return v_f, v_l
