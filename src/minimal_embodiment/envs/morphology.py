"""Differentiable morphology parameterizations and MJX model transforms."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

DEFAULT_TWO_LINK_DENSITY: float = 1000.0


@dataclass(frozen=True)
class Bounds:
    """Smooth bijection between unconstrained R^d logits z and bounded morphology phi."""

    low: jax.Array
    high: jax.Array
    eps: float = 1e-6

    def __post_init__(self) -> None:
        low_np = np.asarray(self.low, dtype=np.float64)
        high_np = np.asarray(self.high, dtype=np.float64)
        if low_np.shape != high_np.shape:
            raise ValueError(
                f"Bounds low/high shape mismatch: {low_np.shape} vs {high_np.shape}"
            )
        if not np.all(low_np < high_np):
            raise ValueError("Bounds must satisfy low < high elementwise.")
        if not (0.0 < self.eps < 0.5):
            raise ValueError("Bounds.eps must lie strictly in (0, 0.5).")

    def decode(self, z: jax.Array) -> jax.Array:
        """Map unconstrained logits z -> admissible phi = low + (high - low) * sigmoid(z)."""
        z_arr = jnp.asarray(z)
        dtype = jnp.result_type(z_arr, jnp.float32)
        z_arr = z_arr.astype(dtype)
        low = jnp.asarray(self.low, dtype=dtype)
        high = jnp.asarray(self.high, dtype=dtype)
        return low + (high - low) * jax.nn.sigmoid(z_arr)

    def encode(self, phi: jax.Array) -> jax.Array:
        """Inverse map from admissible phi -> unconstrained logits z."""
        phi_arr = jnp.asarray(phi)
        dtype = jnp.result_type(phi_arr, jnp.float32)
        phi_arr = phi_arr.astype(dtype)
        low = jnp.asarray(self.low, dtype=dtype)
        high = jnp.asarray(self.high, dtype=dtype)
        u = (phi_arr - low) / (high - low)
        u = jnp.clip(u, self.eps, 1.0 - self.eps)
        return jnp.log(u / (1.0 - u))


def cylinder_mass_and_inertia(
    length: jax.Array | float,
    radius: jax.Array | float,
    density: jax.Array | float = DEFAULT_TWO_LINK_DENSITY,
) -> tuple[jax.Array, jax.Array]:
    """Compute mass and principal inertia [I_xx, I_yy, I_zz] of a z-aligned solid cylinder.

    MuJoCo cylinder geoms are aligned along their local z-axis with half-length L/2.
    For a uniform solid cylinder of length L, radius r, and density rho:
      m = rho * pi * r^2 * L
      I_xx = I_yy = (1/12) * m * (3 * r^2 + L^2)
      I_zz = (1/2) * m * r^2
    """
    length_arr = jnp.asarray(length)
    radius_arr = jnp.asarray(radius)
    density_arr = jnp.asarray(density)
    mass = density_arr * jnp.pi * (radius_arr**2) * length_arr
    i_perp = (1.0 / 12.0) * mass * (3.0 * (radius_arr**2) + (length_arr**2))
    i_axis = 0.5 * mass * (radius_arr**2)
    inertia = jnp.stack([i_perp, i_perp, i_axis], axis=-1)
    return mass, inertia


TWO_LINK_XML: str = """
<mujoco model="two_link_arm">
  <compiler angle="radian" coordinate="local"/>
  <option integrator="Euler" solver="Newton" iterations="1" timestep="0.01" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>

  <visual>
    <global offwidth="640" offheight="480"/>
    <rgba haze="0.12 0.14 0.18 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient"
             rgb1="0.14 0.17 0.22" rgb2="0.06 0.08 0.11" width="256" height="256"/>
  </asset>

  <worldbody>
    <light pos="0 -3 3" dir="0 1 -1" diffuse="0.9 0.9 0.9" specular="0.2 0.2 0.2"/>
    <camera name="side" pos="0 -2.4 -0.15" xyaxes="1 0 0 0 0 1" fovy="45"/>

    <geom name="base_mount" type="sphere" pos="0 0 0" size="0.045"
          contype="0" conaffinity="0" rgba="0.75 0.78 0.84 1"/>
    <site name="target" pos="0.45 0 -0.45" size="0.04" rgba="0.95 0.28 0.22 0.95"/>

    <body name="link1" pos="0 0 0">
      <joint name="shoulder" type="hinge" axis="0 1 0" damping="0.15" armature="0.01"/>
      <inertial pos="0 0 -0.25" mass="1.4137167" diaginertia="0.0297704 0.0297704 0.0006362"/>
      <geom name="link1_geom" type="cylinder" pos="0 0 -0.25" size="0.03 0.25"
            contype="0" conaffinity="0" rgba="0.22 0.56 0.88 1"/>

      <body name="link2" pos="0 0 -0.5">
        <joint name="elbow" type="hinge" axis="0 1 0" damping="0.15" armature="0.01"/>
        <inertial pos="0 0 -0.25" mass="1.4137167" diaginertia="0.0297704 0.0297704 0.0006362"/>
        <geom name="link2_geom" type="cylinder" pos="0 0 -0.25" size="0.03 0.25"
              contype="0" conaffinity="0" rgba="0.18 0.78 0.58 1"/>
        <site name="ee" pos="0 0 -0.5" size="0.032" rgba="0.98 0.82 0.18 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="shoulder_motor" joint="shoulder" gear="30.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="elbow_motor" joint="elbow" gear="30.0" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


DEFAULT_TWO_LINK_BOUNDS = Bounds(
    low=jnp.array([0.15, 0.15, 0.015, 0.015], dtype=jnp.float32),
    high=jnp.array([0.75, 0.75, 0.055, 0.055], dtype=jnp.float32),
)

DEFAULT_TWO_LINK_PHI = jnp.array([0.45, 0.45, 0.03, 0.03], dtype=jnp.float32)


@dataclass(frozen=True)
class TwoLinkIds:
    """Static MuJoCo element IDs required for pure functional morphology updates."""

    link1_body_id: int
    link2_body_id: int
    link1_geom_id: int
    link2_geom_id: int
    ee_site_id: int
    target_site_id: int


def build_two_link_base() -> tuple[mujoco.MjModel, mjx.Model, TwoLinkIds]:
    """Compile the contact-free planar two-link arm into CPU MuJoCo and JAX MJX models."""
    mj_model = mujoco.MjModel.from_xml_string(TWO_LINK_XML)
    mjx_model = mjx.put_model(mj_model, impl="jax")
    ids = TwoLinkIds(
        link1_body_id=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "link1"),
        link2_body_id=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "link2"),
        link1_geom_id=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "link1_geom"),
        link2_geom_id=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "link2_geom"),
        ee_site_id=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "ee"),
        target_site_id=mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "target"),
    )
    return mj_model, mjx_model, ids


def apply_two_link_morphology(
    mjx_model: mjx.Model,
    phi: jax.Array,
    ids: TwoLinkIds,
    density: float = DEFAULT_TWO_LINK_DENSITY,
) -> mjx.Model:
    """Differentiably update all kinematic, visual, and inertial fields for phi = [l1, l2, r1, r2].

    Explicitly recomputes:
      - body_pos
      - body_ipos
      - body_mass
      - body_inertia
      - geom_pos
      - geom_size
      - site_pos
    """
    phi_arr = jnp.asarray(phi)
    l1, l2, r1, r2 = phi_arr[0], phi_arr[1], phi_arr[2], phi_arr[3]

    m1, inertia1 = cylinder_mass_and_inertia(l1, r1, density=density)
    m2, inertia2 = cylinder_mass_and_inertia(l2, r2, density=density)

    zero = jnp.zeros_like(l1)

    body_pos = mjx_model.body_pos.at[ids.link2_body_id].set(
        jnp.stack([zero, zero, -l1])
    )
    body_ipos = (
        mjx_model.body_ipos.at[ids.link1_body_id]
        .set(jnp.stack([zero, zero, -0.5 * l1]))
        .at[ids.link2_body_id]
        .set(jnp.stack([zero, zero, -0.5 * l2]))
    )
    body_mass = (
        mjx_model.body_mass.at[ids.link1_body_id]
        .set(m1)
        .at[ids.link2_body_id]
        .set(m2)
    )
    body_inertia = (
        mjx_model.body_inertia.at[ids.link1_body_id]
        .set(inertia1)
        .at[ids.link2_body_id]
        .set(inertia2)
    )
    geom_pos = (
        mjx_model.geom_pos.at[ids.link1_geom_id]
        .set(jnp.stack([zero, zero, -0.5 * l1]))
        .at[ids.link2_geom_id]
        .set(jnp.stack([zero, zero, -0.5 * l2]))
    )
    geom_size = (
        mjx_model.geom_size.at[ids.link1_geom_id]
        .set(jnp.stack([r1, 0.5 * l1, zero]))
        .at[ids.link2_geom_id]
        .set(jnp.stack([r2, 0.5 * l2, zero]))
    )
    site_pos = mjx_model.site_pos.at[ids.ee_site_id].set(
        jnp.stack([zero, zero, -l2])
    )

    return mjx_model.replace(
        body_pos=body_pos,
        body_ipos=body_ipos,
        body_mass=body_mass,
        body_inertia=body_inertia,
        geom_pos=geom_pos,
        geom_size=geom_size,
        site_pos=site_pos,
    )


def apply_two_link_morphology_cpu(
    phi: np.ndarray | jax.Array,
    ids: TwoLinkIds,
    target_xz: tuple[float, float] | None = None,
    density: float = DEFAULT_TWO_LINK_DENSITY,
) -> mujoco.MjModel:
    """Apply morphology phi = [l1, l2, r1, r2] to a fresh CPU MjModel copy for rendering."""
    model = mujoco.MjModel.from_xml_string(TWO_LINK_XML)
    l1, l2, r1, r2 = [float(x) for x in np.asarray(phi, dtype=np.float64)]

    m1, i1 = cylinder_mass_and_inertia(l1, r1, density=density)
    m2, i2 = cylinder_mass_and_inertia(l2, r2, density=density)

    model.body_pos[ids.link2_body_id] = [0.0, 0.0, -l1]
    model.body_ipos[ids.link1_body_id] = [0.0, 0.0, -0.5 * l1]
    model.body_ipos[ids.link2_body_id] = [0.0, 0.0, -0.5 * l2]
    model.body_mass[ids.link1_body_id] = float(m1)
    model.body_mass[ids.link2_body_id] = float(m2)
    model.body_inertia[ids.link1_body_id] = np.asarray(i1, dtype=np.float64)
    model.body_inertia[ids.link2_body_id] = np.asarray(i2, dtype=np.float64)
    model.geom_pos[ids.link1_geom_id] = [0.0, 0.0, -0.5 * l1]
    model.geom_pos[ids.link2_geom_id] = [0.0, 0.0, -0.5 * l2]
    model.geom_size[ids.link1_geom_id] = [r1, 0.5 * l1, 0.0]
    model.geom_size[ids.link2_geom_id] = [r2, 0.5 * l2, 0.0]
    model.site_pos[ids.ee_site_id] = [0.0, 0.0, -l2]
    if target_xz is not None:
        model.site_pos[ids.target_site_id] = [float(target_xz[0]), 0.0, float(target_xz[1])]

    # Recompute derived MuJoCo constants (subtreemass, invweight0, etc.) for CPU mj_step safety.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model
