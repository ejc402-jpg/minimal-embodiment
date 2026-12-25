# AGENTS.md — Minimal Embodiment Repository

This file guides coding agents and human contributors working on the **Minimal Embodiment** repository (Generalized Hypergradient Estimation for Stackelberg Policy Optimization + differentiable MJX co-design testbed).

## Environment & Tooling
- **Python & Dependency Management**: Always use `uv` (`uv sync`, `uv run ...`, `uv add ...`). Never use global `pip`, `npm`, or `yarn`.
- **Target Python**: 3.12+ (see `.python-version`).
- **Core Stack**: `jax`, `mujoco` / `mujoco-mjx` (`impl="jax"`), `flax` (`flax.linen`), `optax`, `evosax` (`evosax.algorithms.CMA_ES`), `mediapy`, `matplotlib`, `pytest`, `ruff`.
- **Verification Commands**:
  - `uv run ruff check .`
  - `uv run pytest`
  - `uv run python scripts/verify_grads.py` (MJX `two_link` autodiff gate)
  - `uv run python scripts/run_ghe_validation.py --env both --trials 128` (Track 1 Sec. 5.1 validation)
  - `uv run python scripts/run_stackelberg_two_link.py --outer-steps 10` (Track 2A Stackelberg PPO pilot)

## Repository Layout
- `docs/SPEC.md` — Mathematical formulation for GHE (Prop. 2, Alg. 1, Sec. 5.1) and the preserved `two_link` MJX testbed.
- `src/minimal_embodiment/ghe/finite_mdp.py` — Exact-enumeration 2-phase finite leader–follower MDP (`float64`).
- `src/minimal_embodiment/ghe/lqr.py` — Exact Gauss–Hermite stochastic Gaussian leader–follower LQR (`float64`).
- `src/minimal_embodiment/ghe/estimators.py` — Proposition 2 score estimators, matrix-free CG with negative-curvature detection, Algorithm 1 GHE, 2-fold cross-fitting, empirical $\hat{\rho}$, plug-in baseline, and Theorems 3/5/8/10 diagnostics.
- `src/minimal_embodiment/stackelberg/` — Track 2A Residual-Corrected Stackelberg PPO (`dice.py` discounted Loaded DiCE HVP & pytree CG, `policies.py` Gaussian leader/follower & separated `DualCritic`, `rollout.py` misaligned `two_link` rollouts, `trainer.py` Algorithm 1 + PPO + fresh retraining).
- `src/minimal_embodiment/envs/morphology.py` — Bounded morphology parameterization (`Bounds`), analytic cylinder inertia, `TWO_LINK_XML`, and functional MJX/CPU model updates.
- `src/minimal_embodiment/algos/policies.py` — `MLPPolicy`, `MorphConditionedPolicy`, `HypernetPolicy`.
- `src/minimal_embodiment/algos/optimizers.py` — Differentiable MJX rollouts, Joint (A), Unrolled Bilevel (C), and CMA-ES baseline.
- `scripts/run_ghe_validation.py` — Paper Section 5.1 Monte Carlo validation sweeps (a)–(f) and summary plots.
- `scripts/run_stackelberg_two_link.py` — Track 2A `two_link` Stackelberg PPO pilot comparison and fresh-controller retraining.
- `scripts/verify_grads.py` — `float64` analytical vs. finite-difference MJX gradient gate.
- `scripts/run_experiment.py` — CLI for `two_link` co-design experiments (supports `--warm-start / --no-warm-start`).
- `tests/test_ghe.py`, `tests/test_stackelberg.py`, & `tests/test_morphology.py` — Unit tests for Track 1 GHE, Track 2A Stackelberg PPO, and MJX `two_link`.

## Critical Engineering Invariants
1. **GHE Pilot/Eval Independence**:
   - Never use evaluation batch $\mathcal{D}_1$ when computing pilot curvature, scalar pilot rescaling $\gamma$, or pilot solves $(u, W)$.
   - Always use `float64` (`jax.config.update("jax_enable_x64", True)`) for exact ground-truth benchmarks and finite-difference verification.
   - Do not invert the evaluation return Hessian $\hat{A}$; only apply it as a matrix-free vector product $\hat{A} u$ in the residual $r = \hat{b} - \hat{A} u$.
2. **MJX Autodiff & Physical Consistency**:
   - Compile differentiable MJX models with `impl="jax"` and `solver="Newton" iterations="1"` for contact-free reverse-mode AD.
   - Recompute all 7 kinematic/inertial fields (`body_pos`, `body_ipos`, `body_mass`, `body_inertia`, `geom_pos`, `geom_size`, `site_pos`) together, and call `mujoco.mj_setConst` on CPU `MjModel` mutations.
3. **Artifacts & Outputs**:
   - Do not commit generated artifacts in `outputs/`, `*.mp4`, `*.gif`, or `repo_dump.md` (gitignored).
