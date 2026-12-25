# AGENTS.md — Minimal Embodiment Co-Design Repository

This file guides coding agents and human contributors working on the **Minimal Embodiment** differentiable morphology + control co-design research codebase.

## Environment & Tooling
- **Python & Dependency Management**: Always use `uv` (`uv sync`, `uv run ...`, `uv add ...`). Never use global `pip`, `npm`, or `yarn`.
- **Target Python**: 3.12+ (see `.python-version`).
- **Core Stack**: `jax`, `mujoco` / `mujoco-mjx` (`impl="jax"` for differentiable CPU/GPU rollouts), `flax` (`flax.linen`), `optax`, `evosax` (`evosax.algorithms.CMA_ES`), `mediapy`, `matplotlib`, `pytest`, `ruff`.
- **Linting & Tests**:
  - `uv run ruff check .`
  - `uv run pytest`
  - `uv run python scripts/verify_grads.py` (Week 1 gradient gate)

## Repository Layout
- `docs/SPEC.md` — Technical specification, mathematical formulation, MJX autodiff caveats, and multi-week roadmap.
- `src/minimal_embodiment/envs/morphology.py` — Bounded morphology parameterization (`Bounds`), analytic rigid-body inertia helpers, MJCF definitions (`TWO_LINK_XML`), and pure functional MJX model updates (`apply_two_link_morphology`).
- `src/minimal_embodiment/algos/policies.py` — Neural policies (`MLPPolicy`, `MorphConditionedPolicy`, `HypernetPolicy`).
- `src/minimal_embodiment/algos/optimizers.py` — Differentiable rollouts (`make_rollout_loss`), Approach A (`make_joint_step`), Approach C (`make_unrolled_bilevel_step`), and derivative-free CMA-ES baseline (`run_cma_es_baseline`).
- `scripts/verify_grads.py` — Analytical `jax.grad` vs. central finite-difference verification gate for direct morphology gradients and unrolled bilevel hypergradients.
- `scripts/run_experiment.py` — Unified CLI for running co-design experiments, logging CSV metrics, and rendering morphology-evolution media to `outputs/`.
- `tests/` — Unit tests covering morphology transforms, inertial consistency, and finite-gradient checks.

## Critical Engineering Invariants
1. **MJX Autodiff Cleanliness**:
   - Always compile differentiable MJX models with `impl="jax"` (`mjx.put_model(mj_model, impl="jax")`).
   - For reverse-mode `jax.grad` through `mjx.step`, contact-free XML models must set `solver="Newton" iterations="1" timestep="0.01"` (avoiding `lax.while_loop` inside iterative constraint solvers, which breaks reverse-mode AD in JAX).
2. **Physical Consistency on Morphology Updates**:
   - Never mutate only `geom_size` or `body_pos`. Every differentiable morphology update via `mjx_model.replace(...)` must recompute `body_pos`, `body_ipos`, `body_mass`, `body_inertia`, `geom_pos`, `geom_size`, and `site_pos` consistently from the same morphology vector $\phi$.
3. **Unconstrained Optimization Space**:
   - Optimize unconstrained logits $z \in \mathbb{R}^d$ and map to physically admissible $\phi = \text{low} + (\text{high} - \text{low}) \cdot \sigma(z)$ via `Bounds`.
4. **Functional Purity & JAX Compatibility**:
   - Rollout and update functions must remain pure JAX functions compatible with `jax.jit`, `jax.vmap`, `jax.grad`, and `jax.lax.scan`.
   - When unrolling inner SGD steps in bilevel optimization, apply gradient clipping (`optax.clip_by_global_norm` or norm-based clipping) to prevent exploding hypergradients.
5. **Artifacts & Outputs**:
   - Do not commit generated artifacts in `outputs/`, `*.mp4`, or `*.gif` (gitignored).
