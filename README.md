# Minimal Embodiment

Differentiable robot morphology and control co-design in **MuJoCo MJX** (`mujoco-mjx` + JAX).

## Quickstart

This repository uses [`uv`](https://docs.astral.sh/uv/) for deterministic Python 3.12 environment management (do not use global `pip`).

```bash
uv sync
```

Verify code quality, tests, and the Week 1 analytical gradient gate:

```bash
uv run ruff check .
uv run pytest
uv run python scripts/verify_grads.py
```

## Week 1 Gradient Verification Gate

`scripts/verify_grads.py` validates reverse-mode `jax.grad` through multi-step `mjx.step` rollouts against central finite differences ($\epsilon = 10^{-4}$) for:

1. **Direct morphology gradient** $\frac{\partial \mathcal{L}}{\partial z}$ (Approach A)
2. **Unrolled $K=5$ bilevel hypergradient** $\frac{\partial F}{\partial z}$ through clipped inner SGD updates (Approach C)

Both gradients must exceed **0.999 cosine similarity** to pass.

### Important MJX Autodiff Caveat (`iterations="1"`)

In MuJoCo MJX (`impl="jax"`), iterative constraint solvers with `iterations > 1` internally dispatch `jax.lax.while_loop`, which does not support reverse-mode automatic differentiation (`jax.grad`). For contact-free linkages such as our Week 1 planar two-link arm (`TWO_LINK_XML`), we configure:

```xml
<option integrator="Euler" solver="Newton" iterations="1" timestep="0.01" gravity="0 0 -9.81">
  <flag contact="disable"/>
</option>
```

Every differentiable morphology update in `apply_two_link_morphology` recomputes `body_pos`, `body_ipos`, `body_mass`, `body_inertia`, `geom_pos`, `geom_size`, and `site_pos` consistently via `mjx_model.replace(...)` so gradients respect rigid-body inertia as well as kinematics.

## Running Co-Design Experiments

Use `scripts/run_experiment.py` to compare co-design methods on `two_link` and save CSV metrics plus a `mujoco.Renderer` morphology-evolution animation (MP4 when `ffmpeg` is available, GIF fallback otherwise) to `outputs/`:

```bash
# Approach A: Joint gradient co-design
uv run python scripts/run_experiment.py --env two_link --algo joint --outer-steps 30 --seed 0

# Approach C: Unrolled bilevel co-design (K=5 inner SGD updates)
uv run python scripts/run_experiment.py --env two_link --algo bilevel --outer-steps 30 --inner-steps 5 --seed 0

# Derivative-free CMA-ES baseline (evosax)
uv run python scripts/run_experiment.py --env two_link --algo cma_es --outer-steps 20 --inner-steps 5 --seed 0
```

You can also select amortized policy architectures via `--policy {mlp,morph_conditioned,hypernet}` (Approaches B1 & B2).

## Repository Structure

- `docs/SPEC.md` — Mathematical formulation, policy/optimizer architecture, and engineering invariants.
- `src/minimal_embodiment/envs/morphology.py` — `Bounds`, analytic `cylinder_mass_and_inertia`, `TWO_LINK_XML`, and differentiable MJX model transforms.
- `src/minimal_embodiment/algos/policies.py` — `MLPPolicy`, `MorphConditionedPolicy`, and `HypernetPolicy`.
- `src/minimal_embodiment/algos/optimizers.py` — `make_rollout_loss`, `make_joint_step`, `make_unrolled_bilevel_step`, and `run_cma_es_baseline`.
- `scripts/verify_grads.py` — Week 1 analytical vs. finite-difference gradient gate.
- `scripts/run_experiment.py` — Unified experiment runner and morphology-evolution renderer.
- `tests/test_morphology.py` — Unit tests for morphology transforms, inertia, policies, and finite gradients.

## Roadmap

1. **Week 1 — `TwoLinkArm` (Complete)**: Contact-free planar arm, exact reverse-mode AD verification (`dL/dz` and `K=5` bilevel `dF/dz`), Joint / Bilevel / CMA-ES baselines, and policy conditioning modules.
2. **Week 2 — `Hopper`**: Smooth contact modeling in MJX, planar locomotion co-design (torso/thigh/leg/foot geometry), and implicit vs. unrolled hypergradient comparison.
3. **Week 3 — `HalfCheetah`**: Multi-segment dynamic locomotion with amortized `MorphConditionedPolicy` (B1) and `HypernetPolicy` (B2).
4. **Week 4 — `Ant`**: 3D quadrupedal morphology co-design, mass-efficiency Pareto frontiers, and full benchmark evaluation across Approaches A, B1, B2, C, and CMA-ES.
