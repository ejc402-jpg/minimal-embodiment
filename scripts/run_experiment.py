"""Unified CLI for Minimal Embodiment co-design experiments."""

from __future__ import annotations

import os

# Prefer headless EGL rendering when no display backend is configured.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import shutil
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mediapy as media
import mujoco
import numpy as np
import optax
from PIL import Image, ImageDraw

from minimal_embodiment.algos.optimizers import (
    TWO_LINK_ACTION_DIM,
    TWO_LINK_OBS_DIM,
    make_joint_step,
    make_rollout_loss,
    make_unrolled_bilevel_step,
    rollout_trajectory,
    run_cma_es_baseline,
    sample_two_link_batch,
)
from minimal_embodiment.algos.policies import (
    HypernetPolicy,
    MLPPolicy,
    MorphConditionedPolicy,
)
from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_BOUNDS,
    DEFAULT_TWO_LINK_PHI,
    TwoLinkIds,
    apply_two_link_morphology_cpu,
    build_two_link_base,
)


def _build_policy(policy_name: str) -> tuple[Any, bool]:
    if policy_name == "mlp":
        return MLPPolicy(action_dim=TWO_LINK_ACTION_DIM), False
    if policy_name == "morph_conditioned":
        return MorphConditionedPolicy(action_dim=TWO_LINK_ACTION_DIM), True
    if policy_name == "hypernet":
        return HypernetPolicy(action_dim=TWO_LINK_ACTION_DIM), True
    raise ValueError(f"Unsupported policy: {policy_name}")


def _annotate_frame(frame: np.ndarray, label: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (img.width, 24)], fill=(15, 18, 24))
    draw.text((8, 6), label, fill=(240, 244, 248))
    return np.asarray(img)


def _render_morphology_evolution(
    snapshots: list[tuple[int, np.ndarray, Any, float]],
    base_mjx_model: Any,
    ids: TwoLinkIds,
    policy: Any,
    condition_on_phi: bool,
    horizon: int,
    output_stem: Path,
    media_format: str = "auto",
) -> Path:
    eval_target = jnp.array([0.55, -0.55], dtype=jnp.float32)
    eval_qpos0 = jnp.array([0.25, -0.35], dtype=jnp.float32)
    frames: list[np.ndarray] = []

    for step, phi_np, theta, loss_val in snapshots:
        phi_jax = jnp.asarray(phi_np, dtype=jnp.float32)
        qpos_seq = np.asarray(
            rollout_trajectory(
                base_mjx_model=base_mjx_model,
                ids=ids,
                phi=phi_jax,
                policy=policy,
                theta=theta,
                target_xz=eval_target,
                init_qpos=eval_qpos0,
                horizon=horizon,
                condition_on_phi=condition_on_phi,
            )
        )
        mj_model = apply_two_link_morphology_cpu(
            phi=phi_np,
            ids=ids,
            target_xz=(float(eval_target[0]), float(eval_target[1])),
        )
        mj_data = mujoco.MjData(mj_model)
        label = (
            f"step={step} | L=({phi_np[0]:.2f},{phi_np[1]:.2f}) "
            f"r=({phi_np[2]:.3f},{phi_np[3]:.3f}) | loss={loss_val:.3f}"
        )

        with mujoco.Renderer(mj_model, height=320, width=320) as renderer:
            for qpos in qpos_seq[::2]:
                mj_data.qpos[:] = qpos
                mujoco.mj_forward(mj_model, mj_data)
                renderer.update_scene(mj_data, camera="side")
                frame = renderer.render()
                frames.append(_annotate_frame(frame, label))

    use_mp4 = media_format == "mp4" or (
        media_format == "auto" and shutil.which("ffmpeg") is not None
    )
    if use_mp4:
        out_path = output_stem.with_suffix(".mp4")
        media.write_video(str(out_path), frames, fps=20)
        return out_path

    out_path = output_stem.with_suffix(".gif")
    pil_frames = [Image.fromarray(f) for f in frames]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=50,
        loop=0,
    )
    return out_path


def _write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _select_snapshot_steps(outer_steps: int, max_snapshots: int = 6) -> set[int]:
    if outer_steps <= max_snapshots:
        return set(range(outer_steps))
    indices = np.linspace(0, outer_steps - 1, num=max_snapshots, dtype=int)
    return {int(i) for i in indices}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Minimal Embodiment co-design experiments.")
    parser.add_argument("--env", choices=["two_link"], default="two_link")
    parser.add_argument("--algo", choices=["joint", "bilevel", "cma_es"], default="bilevel")
    parser.add_argument(
        "--policy",
        choices=["mlp", "morph_conditioned", "hypernet"],
        default="mlp",
    )
    parser.add_argument("--outer-steps", type=int, default=30)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--theta-lr", type=float, default=3e-3)
    parser.add_argument("--z-lr", type=float, default=5e-2)
    parser.add_argument("--inner-lr", type=float, default=1e-2)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--media-format", choices=["auto", "mp4", "gif"], default="auto")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, base_mjx_model, ids = build_two_link_base()
    bounds = DEFAULT_TWO_LINK_BOUNDS
    policy, condition_on_phi = _build_policy(args.policy)

    key = jax.random.key(args.seed)
    key, pol_key = jax.random.split(key)
    dummy_obs = jnp.zeros((TWO_LINK_OBS_DIM,), dtype=jnp.float32)
    dummy_phi = DEFAULT_TWO_LINK_PHI
    if condition_on_phi:
        theta = policy.init(pol_key, dummy_obs, dummy_phi)
    else:
        theta = policy.init(pol_key, dummy_obs)

    z = bounds.encode(DEFAULT_TWO_LINK_PHI)
    loss_fn = make_rollout_loss(
        base_mjx_model=base_mjx_model,
        ids=ids,
        bounds=bounds,
        policy=policy,
        horizon=args.horizon,
        condition_on_phi=condition_on_phi,
    )

    snapshot_steps = _select_snapshot_steps(args.outer_steps)
    snapshots: list[tuple[int, np.ndarray, Any, float]] = []
    rows: list[dict[str, float]] = []

    if args.algo == "joint":
        theta_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.theta_lr))
        z_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.z_lr))
        theta_opt_state = theta_tx.init(theta)
        z_opt_state = z_tx.init(z)
        step_fn = make_joint_step(loss_fn, theta_tx, z_tx)

        for step in range(args.outer_steps):
            key, batch_key = jax.random.split(key)
            targets, init_qpos = sample_two_link_batch(batch_key, args.batch_size)
            theta, z, theta_opt_state, z_opt_state, metrics = step_fn(
                theta, z, theta_opt_state, z_opt_state, targets, init_qpos
            )
            phi_np = np.asarray(bounds.decode(z), dtype=np.float32)
            loss_val = float(metrics["loss"])
            rows.append(
                {
                    "step": float(step),
                    "loss": loss_val,
                    "grad_theta_norm": float(metrics["grad_theta_norm"]),
                    "grad_z_norm": float(metrics["grad_z_norm"]),
                    "l1": float(phi_np[0]),
                    "l2": float(phi_np[1]),
                    "r1": float(phi_np[2]),
                    "r2": float(phi_np[3]),
                }
            )
            if step in snapshot_steps:
                snapshots.append((step, phi_np.copy(), theta, loss_val))

    elif args.algo == "bilevel":
        z_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.z_lr))
        z_opt_state = z_tx.init(z)
        step_fn = make_unrolled_bilevel_step(
            loss_fn=loss_fn,
            z_tx=z_tx,
            inner_steps=args.inner_steps,
            inner_lr=args.inner_lr,
            max_grad_norm=1.0,
            warm_start=True,
        )

        for step in range(args.outer_steps):
            key, in_key, out_key = jax.random.split(key, 3)
            in_targets, in_qpos = sample_two_link_batch(in_key, args.batch_size)
            out_targets, out_qpos = sample_two_link_batch(out_key, args.batch_size)
            theta, z, z_opt_state, metrics = step_fn(
                theta, z, z_opt_state, in_targets, in_qpos, out_targets, out_qpos
            )
            phi_np = np.asarray(bounds.decode(z), dtype=np.float32)
            loss_val = float(metrics["loss"])
            rows.append(
                {
                    "step": float(step),
                    "loss": loss_val,
                    "inner_loss_start": float(metrics["inner_loss_start"]),
                    "inner_loss_end": float(metrics["inner_loss_end"]),
                    "grad_z_norm": float(metrics["grad_z_norm"]),
                    "l1": float(phi_np[0]),
                    "l2": float(phi_np[1]),
                    "r1": float(phi_np[2]),
                    "r2": float(phi_np[3]),
                }
            )
            if step in snapshot_steps:
                snapshots.append((step, phi_np.copy(), theta, loss_val))

    else:  # cma_es
        init_phi = np.asarray(bounds.decode(z), dtype=np.float32)
        best_z, best_theta, rows = run_cma_es_baseline(
            loss_fn=loss_fn,
            theta_init=theta,
            z_init=z,
            bounds=bounds,
            outer_steps=args.outer_steps,
            inner_steps=args.inner_steps,
            inner_lr=args.inner_lr,
            population_size=args.population_size,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        z = best_z
        theta = best_theta
        final_phi = np.asarray(bounds.decode(best_z), dtype=np.float32)
        snapshots.append((0, init_phi, theta, rows[0]["loss"]))
        for step in sorted(snapshot_steps):
            if step == 0 or step == args.outer_steps - 1:
                continue
            r = rows[step]
            snapshots.append(
                (step, np.array([r["l1"], r["l2"], r["r1"], r["r2"]], dtype=np.float32), theta, r["loss"])
            )
        snapshots.append((args.outer_steps - 1, final_phi, best_theta, rows[-1]["best_loss"]))

    stem = args.output_dir / f"{args.env}_{args.algo}_seed{args.seed}"
    csv_path = stem.with_suffix(".csv")
    _write_csv(csv_path, rows)

    final_phi = np.asarray(bounds.decode(z), dtype=np.float32)
    print(
        f"Finished {args.env}/{args.algo} (seed={args.seed}) | "
        f"final_loss={rows[-1]['loss']:.4f} | "
        f"phi=[L1={final_phi[0]:.3f}, L2={final_phi[1]:.3f}, r1={final_phi[2]:.4f}, r2={final_phi[3]:.4f}]"
    )
    print(f"Saved metrics CSV -> {csv_path}")

    if not args.no_render and snapshots:
        media_path = _render_morphology_evolution(
            snapshots=snapshots,
            base_mjx_model=base_mjx_model,
            ids=ids,
            policy=policy,
            condition_on_phi=condition_on_phi,
            horizon=args.horizon,
            output_stem=stem,
            media_format=args.media_format,
        )
        print(f"Saved morphology evolution media -> {media_path}")


if __name__ == "__main__":
    main()
