# Minimal Embodiment

**Generalized Hypergradient Estimation (GHE)** for Stackelberg Policy Optimization and differentiable robot morphology–control co-design in **JAX** & **MuJoCo MJX**.

## Quickstart

This repository uses [`uv`](https://docs.astral.sh/uv/) for deterministic Python 3.12 environment management (do not use global `pip`).

```bash
uv sync
```

Run linting, unit tests, and verification checks:

```bash
uv run ruff check .
uv run pytest
uv run python scripts/verify_grads.py
```

## Track 1: Controlled GHE Validation (Paper Section 5.1)

`src/minimal_embodiment/ghe/` provides exact `float64` ground-truth leader–follower benchmarks (`FiniteTwoPhaseMDP` by exact enumeration and `StochasticDesignLQR` by exact Gauss–Hermite quadrature) together with Proposition 2 score estimators and matrix-free **Algorithm 1 GHE**:

$$\hat{g}_\rho = \hat{a} + \hat{B} u + \rho \tilde{B} w, \qquad (\tilde{A} + \delta I) u = \tilde{b}, \qquad (\tilde{A} + \delta I) w = \hat{b} - \hat{A} u$$

Run all four controlled Monte Carlo validation sweeps (damping/conditioning, pilot–eval split with fixed vs. shrinking $\delta$, $\rho$ vs. oracle $\rho^*$ and cross-fitted $\hat{\rho}$, and Fisher vs. return-Hessian curvature ablation):

```bash
uv run python scripts/run_ghe_validation.py --env both --trials 128 --seed 0
```

CSV summaries and 2×3 validation plots (Sweeps a–e + high-$N$ LQR curvature scaling) are written to `outputs/ghe_validation_<env>.png`.

## Track 2A: Residual-Corrected Stackelberg PPO (`two_link`)

`src/minimal_embodiment/stackelberg/` implements stochastic leader–follower Stackelberg PPO on `two_link` with misaligned returns ($R_L \neq R_F$), separated frozen critics `(V^F, V^L)`, discounted Loaded DiCE matrix-free HVP (outer $\gamma^t$ weight, $\lambda_H = 1.0$), strict total-trajectory budget parity $N = m + n$, Stage 4 diagnostics, and fresh-controller PPO retraining:

```bash
uv run python scripts/run_stackelberg_two_link.py --outer-steps 10 --leader-batch-size 64 --damping-delta 1.0 --scale-fisher-by-return --seeds 0 1 2
```

## Track 2B: Upstream `StackelbergPPO` Benchmark Integration (`../StackelbergPPO`)

The sibling `../StackelbergPPO` directory wraps `YanningDai/StackelbergPPO` (ICLR 2026, Python 3.9 + PyTorch 2.0.1 CUDA + MuJoCo 2.1.0) with Hydra-flagged GHE modes (`ghe_mode={vanilla,ghe_rho0,ghe_rho1,ghe_mid,ghe_cf,ghe_emp}`), unit-consistent discounted self-KL Fisher pilots, PyTorch discounted Loaded DiCE HVPs (`design_opt/utils/ghe.py`), optional Remark 1 misaligned leader costs (`leader_ctrl_cost`, `leader_body_cost`), and `morph_prior=true freeze_leader=true` fresh-controller retraining via `scripts/run_ghe_benchmark.py`.

## Differentiable MJX Testbed (`two_link`)

The preserved contact-free planar two-link reaching arm (`src/minimal_embodiment/envs/morphology.py`) supports reverse-mode `jax.grad` through `mjx.step` (`solver="Newton" iterations="1"`) with consistent analytic cylinder inertia updates across all 7 MJX fields.

Run `scripts/verify_grads.py` (verifying $> 0.999$ cosine similarity vs. central finite differences in `float64`) or compare Joint, Unrolled Bilevel, and CMA-ES baselines:

```bash
# Joint gradient co-design
uv run python scripts/run_experiment.py --env two_link --algo joint --outer-steps 30 --seed 0

# Unrolled bilevel co-design (use --no-warm-start for matched-reset comparison vs. CMA-ES)
uv run python scripts/run_experiment.py --env two_link --algo bilevel --outer-steps 30 --inner-steps 5 --no-warm-start --seed 0

# Derivative-free CMA-ES baseline (evosax)
uv run python scripts/run_experiment.py --env two_link --algo cma_es --outer-steps 20 --inner-steps 5 --seed 0
```

## Repository Structure

- `docs/SPEC.md` — Mathematical specification for GHE (Track 1) and the `two_link` MJX testbed.
- `src/minimal_embodiment/ghe/finite_mdp.py` — Exact-enumeration 2-phase discrete leader–follower MDP.
- `src/minimal_embodiment/ghe/lqr.py` — Exact Gauss–Hermite stochastic Gaussian LQR with design parameters.
- `src/minimal_embodiment/ghe/estimators.py` — Proposition 2 score estimators, matrix-free Algorithm 1 GHE, cross-fitting, empirical $\hat{\rho}$, plug-in baseline, and exact Theorem 3/5/8/10 helpers.
- `src/minimal_embodiment/stackelberg/` — Track 2A Residual-Corrected Stackelberg PPO (`dice.py`, `policies.py`, `rollout.py`, `trainer.py`).
- `src/minimal_embodiment/envs/morphology.py` — `Bounds`, analytic `cylinder_mass_and_inertia`, `TWO_LINK_XML`, and differentiable MJX/CPU model transforms.
- `src/minimal_embodiment/algos/policies.py` — `MLPPolicy`, `MorphConditionedPolicy`, and `HypernetPolicy`.
- `src/minimal_embodiment/algos/optimizers.py` — Differentiable MJX rollouts, Joint, Unrolled Bilevel, and CMA-ES.
- `scripts/run_ghe_validation.py` — Section 5.1 Monte Carlo validation sweeps (a)–(f) and plots.
- `scripts/run_stackelberg_two_link.py` — Track 2A Stackelberg PPO comparison and fresh-controller retraining on `two_link`.
- `scripts/verify_grads.py` — `float64` MJX analytical vs. finite-difference gradient gate.
- `scripts/run_experiment.py` — Unified `two_link` experiment CLI and morphology-evolution renderer.
- `tests/test_ghe.py`, `tests/test_stackelberg.py`, & `tests/test_morphology.py` — Automated unit tests (run via `.github/workflows/ci.yml`).
