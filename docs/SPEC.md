# Minimal Embodiment: Generalized Hypergradient Estimation & Differentiable Co-Design Specification

## 1. Objective & Paper Alignment (Dec 25, 2026)

This repository implements the experimental and validation infrastructure for **Generalized Hypergradient Estimation for Stackelberg Policy Optimization**, alongside a preserved differentiable-physics **MuJoCo MJX** (`two_link`) robot testbed.

We consider a phase-separated leader–follower episode $\tau = (\tau_L, \tau_F)$ with stochastic leader design policy $\pi_\phi^L(\tau_L)$ and follower control policy $\pi_\theta^F(\tau_F \mid \tau_L)$ maximizing:
$$F(\phi) = J_L(\phi, \theta^*(\phi)), \qquad \theta^*(\phi) \in \arg\max_\theta J_F(\phi, \theta)$$
where $R_L \neq R_F$ (e.g., $R_L$ subtracts design/energy cost so $b = \nabla_\theta J_L(\phi, \theta^*) \neq 0$ at $\theta^*$, Remark 1). The Stackelberg hypergradient is:
$$g = \nabla F(\phi) = a + B A^{-1} b$$
with $a = \nabla_\phi J_L$, $b = \nabla_\theta J_L$, $B = \nabla_{\phi\theta}^2 J_F$, and $A = -\nabla_{\theta\theta}^2 J_F$.

---

## 2. Track 1 — Controlled GHE Validation (`src/minimal_embodiment/ghe/`, Paper Sec. 5.1)

### 2.1 Proposition 2 Trajectory Score Estimators
With $S_L = \nabla_\phi \log \pi_\phi^L(\tau_L)$, $S_F = \nabla_\theta \log \pi_\theta^F(\tau_F \mid \tau_L)$, and $K_F = \nabla_{\theta\theta}^2 \log \pi_\theta^F(\tau_F \mid \tau_L)$:
$$\hat{a} = \mathbb{E}_n[R_L S_L], \quad \hat{b} = \mathbb{E}_n[R_L S_F], \quad \hat{B} = \mathbb{E}_n[R_F S_L S_F^\top], \quad \hat{A} = -\mathbb{E}_n[R_F(S_F S_F^\top + K_F)], \quad \hat{I}_F = \mathbb{E}_n[S_F S_F^\top].$$

### 2.2 Matrix-Free Algorithm 1 (Split-Batch GHE)
Partition trajectories into an independent pilot batch $\mathcal{D}_0$ ($m$ trajectories) and evaluation batch $\mathcal{D}_1$ ($n$ trajectories):
1. Compute pilot solve $(\gamma \tilde{A}_{\text{pilot}} + \delta I) u = \tilde{b}$ via matrix-free Conjugate Gradient (with optional Rayleigh-quotient scalar pilot rescaling $\gamma > 0$ when $\tilde{A}_{\text{pilot}} = \tilde{I}_F$ is Fisher, Sec. 7).
2. Evaluate fresh residual $r = \hat{b} - \hat{A}_{\text{eval}} u$ on $\mathcal{D}_1$ using a return-Hessian vector product (never inverted, Sec. 3.8 / Theorem 11).
3. Apply relative-residual guardrail: if $\|r\|_2 / \|\hat{b}\|_2 > \tau_{\text{guard}}$, fall back to $\rho_{\text{eff}} = 0$.
4. Solve second system $(\gamma \tilde{A}_{\text{pilot}} + \delta I) w = r$ via matrix-free CG.
5. Return $\hat{g}_\rho = \hat{a} + \hat{B} u + \rho_{\text{eff}} \tilde{B} w$ for $\rho \in [0, 1]$ (with optional 2-fold cross-fitting and out-of-fold empirical $\hat{\rho}$).

### 2.3 Exact-Ground-Truth Benchmarks (`float64`)
- **`FiniteTwoPhaseMDP` (`ghe/finite_mdp.py`):** 2-phase discrete leader–follower MDP solved to machine precision by exact enumeration over all $M K^2$ trajectories, with tunable conditioning $\mu = \lambda_{\min}(A)$ and misaligned $R_L \neq R_F$.
- **`StochasticDesignLQR` (`ghe/lqr.py`):** Continuous 2D Gaussian leader–follower LQR where leader design $m \sim \mathcal{N}(\phi, \sigma_L^2 I)$ enters control effectiveness $B_{\text{dyn}}(m)$, with exact ground truth via conditional Gaussian covariance propagation + 2D Gauss–Hermite quadrature.

### 2.4 Validation Sweeps (`scripts/run_ghe_validation.py`)
- **(a)** Damping $\delta$ and conditioning $\mu$ (Theorems 3, 5 & Corollary 7).
- **(b)** Pilot/eval split $(m, n)$ at fixed $N = m + n$ with fixed vs. shrinking $\delta \propto m^{-1/2}$ vs. undamped full-sample plug-in (Theorem 9 & Remark 2).
- **(c)** Residual weight $\rho \in [0, 1]$ vs. closed-form oracle $\rho^*$ (Theorem 8) and out-of-fold empirical $\hat{\rho}$.
- **(d)** Curvature ablation: `(Fisher, Fisher)` vs. `(Fisher, Return-Hessian)` (unscaled & rescaled) vs. `(Hessian, Return-Hessian)` (Sec. 3.8 & Theorem 11).

---

## 3. Preserved Differentiable MJX Testbed (`two_link`)

The planar two-link reaching arm (`src/minimal_embodiment/envs/morphology.py`, `algos/policies.py`, `algos/optimizers.py`) is retained as a continuous rigid-body co-design testbed:

### 3.1 Bounded Morphology Parameterization & Cylinder Inertia
- Unconstrained logits $z \in \mathbb{R}^4$ map via $\phi = \phi_{\text{low}} + (\phi_{\text{high}} - \phi_{\text{low}}) \odot \sigma(z)$ with `DEFAULT_TWO_LINK_BOUNDS`:
  $$L_i \in [0.15, 0.75]\,\text{m}, \qquad r_i \in [0.015, 0.055]\,\text{m}.$$
- Each solid cylinder link recomputes $m = \rho \pi r^2 L$, $I_\perp = \frac{1}{12} m (3 r^2 + L^2)$, $I_\parallel = \frac{1}{2} m r^2$, and updates all 7 dependent MJX fields (`body_pos`, `body_ipos`, `body_mass`, `body_inertia`, `geom_pos`, `geom_size`, `site_pos`) via `mjx_model.replace(...)`.
- For CPU physics consistency, `apply_two_link_morphology_cpu` calls `mujoco.mj_setConst` after mutating model fields.

### 3.2 MJX Autodiff Gate (`scripts/verify_grads.py`)
- Contact-free `TWO_LINK_XML` uses `solver="Newton" iterations="1" timestep="0.01"` to avoid `jax.lax.while_loop` inside iterative solvers.
- `scripts/verify_grads.py` (in `float64`) checks analytical `jax.grad` against central finite differences ($\epsilon = 10^{-4}$) for both direct $\partial \mathcal{L} / \partial z$ and unrolled $K=5$ bilevel $\partial F / \partial z$ (`cosine > 0.999`).

---

## 4. Track 2A — Residual-Corrected Stackelberg PPO (`src/minimal_embodiment/stackelberg/`)

- **Discounted Loaded DiCE HVP (`stackelberg/dice.py`):** Computes matrix-free $\hat{A} u = -\nabla_{\theta\theta}^2 L_{\text{LDiCE}}(\theta) u$ using the outer $\gamma^t$ discount weight:
  $$L_{\text{LDiCE}}(\theta) = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{H-1} \gamma^t \Big[\bot(w_{i,t}) - \bot(w_{i,t} - \ell_{i,t})\Big] (G^F_{i,t} - V^F(s_{i,t})),$$
  verified at $\lambda_H = 1.0, \gamma = 0.95$ against exact Proposition 2 trajectory HVP and exact finite-difference discounted Hessian on `StochasticDesignLQR`.
- **Separated & Frozen Critics (`stackelberg/policies.py`, `stackelberg/trainer.py`):** `DualCritic` maintains completely separate `V^F` and `V^L` trunks fitted only on prior follower PPO rollouts and strictly frozen during the leader split-batch GHE step (Alg. 1 Step 2).
- **Strict Budget Parity (`N = m + n`):** `scripts/run_stackelberg_two_link.py` compares `stackelberg_ppo` (unsplit $N$), single-split `ghe_rho0` / `ghe_rho1` / `ghe_mid`, 2-fold cross-fitted `ghe_cf`, and out-of-fold empirical `ghe_emp` with Stage 4 diagnostics ($\|r\|/\|\hat{b}\|$, guardrail rate, $\|\hat{B}u\|/\|\hat{a}\|$, $\|\rho \tilde{B} w\|/\|\hat{B} u\|$) and fresh-controller PPO retraining on discovered $\phi^*$.

---

## 5. Roadmap
- **Track 1 (Implemented):** Exact-ground-truth `finite_mdp` and `lqr` benchmarks, Proposition 2 score estimators, matrix-free Algorithm 1 GHE, cross-fitting, empirical $\hat{\rho}$, Theorem 10 CI coverage, and high-$N$ LQR curvature scaling.
- **Track 2A (Implemented):** Residual-corrected Stackelberg PPO prototype on `two_link` with discounted Loaded DiCE HVP, separated frozen critics, strict budget parity, Stage 4 diagnostics, and fresh-controller retraining.
- **Track 2B (Implemented in sibling `../StackelbergPPO/`):** Integrated PyTorch discounted Loaded DiCE HVP (`design_opt/utils/ghe.py`), unit-consistent discounted self-KL Fisher pilot solves, separated frozen `leader_value_net` for Remark 1 misaligned returns (`leader_ctrl_cost` / `leader_body_cost`), episode-level 2-fold cross-fitting (`ghe_cf` / `ghe_emp`), Stage 4 CSV telemetry, and `morph_prior=true freeze_leader=true` fresh-controller retraining into `YanningDai/StackelbergPPO` (verified on PyTorch 2.0.1 CUDA + MuJoCo 2.1.0 + `cheetah` / `swimmer`).
