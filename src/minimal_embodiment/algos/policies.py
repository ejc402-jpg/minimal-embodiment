"""Neural control policy architectures for differentiable morphology co-design."""

from __future__ import annotations

import itertools
import math

import flax.linen as nn
import jax
import jax.numpy as jnp


def _broadcast_phi(obs: jax.Array, phi: jax.Array) -> jax.Array:
    """Broadcast a 1D morphology vector phi to match any leading batch dims of obs."""
    phi_arr = jnp.asarray(phi, dtype=obs.dtype)
    if phi_arr.ndim == 1 and obs.ndim > 1:
        target_shape = obs.shape[:-1] + (phi_arr.shape[-1],)
        phi_arr = jnp.broadcast_to(phi_arr, target_shape)
    return phi_arr


class MLPPolicy(nn.Module):
    """Standard 2x64 tanh MLP policy used in Approach A (joint) and Approach C (bilevel)."""

    action_dim: int
    hidden_dims: tuple[int, ...] = (64, 64)
    action_scale: float = 1.0

    @nn.compact
    def __call__(self, obs: jax.Array, phi: jax.Array | None = None) -> jax.Array:
        del phi  # Unused; accepted for a uniform call interface across policy families.
        x = obs
        for width in self.hidden_dims:
            x = nn.Dense(width)(x)
            x = jnp.tanh(x)
        actions = jnp.tanh(nn.Dense(self.action_dim)(x))
        return self.action_scale * actions


class MorphConditionedPolicy(nn.Module):
    """Approach B1: 2x64 tanh policy directly conditioned on morphology vector phi."""

    action_dim: int
    hidden_dims: tuple[int, ...] = (64, 64)
    action_scale: float = 1.0

    @nn.compact
    def __call__(self, obs: jax.Array, phi: jax.Array) -> jax.Array:
        phi_b = _broadcast_phi(obs, phi)
        x = jnp.concatenate([obs, phi_b], axis=-1)
        for width in self.hidden_dims:
            x = nn.Dense(width)(x)
            x = jnp.tanh(x)
        actions = jnp.tanh(nn.Dense(self.action_dim)(x))
        return self.action_scale * actions


class HypernetPolicy(nn.Module):
    """Approach B2: Hypernetwork mapping morphology phi -> target policy weights."""

    action_dim: int
    target_hidden_dims: tuple[int, ...] = (32, 32)
    hyper_hidden_dims: tuple[int, ...] = (64, 64)
    action_scale: float = 1.0

    @nn.compact
    def __call__(self, obs: jax.Array, phi: jax.Array) -> jax.Array:
        obs_dim = obs.shape[-1]
        phi_arr = jnp.asarray(phi, dtype=obs.dtype)

        # Hypernetwork trunk: maps morphology phi -> latent embedding h.
        h = phi_arr
        for i, width in enumerate(self.hyper_hidden_dims):
            h = nn.Dense(width, name=f"hyper_fc_{i}")(h)
            h = jnp.tanh(h)

        # Target policy layer dimensions: obs_dim -> target_hidden_dims... -> action_dim.
        layer_dims = (obs_dim, *self.target_hidden_dims, self.action_dim)

        x = obs
        for layer_idx, (in_dim, out_dim) in enumerate(
            itertools.pairwise(layer_dims)
        ):
            weight_init = nn.initializers.lecun_normal()
            raw_w = nn.Dense(
                in_dim * out_dim,
                kernel_init=weight_init,
                name=f"gen_w_{layer_idx}",
            )(h)
            raw_b = nn.Dense(
                out_dim,
                kernel_init=nn.initializers.normal(stddev=0.05),
                name=f"gen_b_{layer_idx}",
            )(h)

            scale = 1.0 / math.sqrt(in_dim)
            w = raw_w.reshape((*h.shape[:-1], in_dim, out_dim)) * scale
            b = raw_b

            # Support both unbatched (obs: [D], phi: [M]) and batched inputs.
            if w.ndim == 2:
                x = jnp.matmul(x, w) + b
            else:
                x = jnp.einsum("...i,...io->...o", x, w) + b

            if layer_idx < len(layer_dims) - 2:
                x = jnp.tanh(x)

        return self.action_scale * jnp.tanh(x)
