# Minimal Embodiment / Generalized Hypergradient Estimation — Presentation Results Summary

*Snapshot Date: 2026-12-27 | Repositories: `ejc402-jpg/minimal-embodiment` (Track 1 + Track 2A) and `ejc402-jpg/StackelbergPPO` (`feat/ghe-integration`, Track 2B)*

---

## 1. Core Idea (1-Slide Framing)
* **Problem:** In bilevel robot morphology–control co-design, the implicit hypergradient is $g = a + B A^{-1} b$ where $A = -\nabla^2_\theta J_F$ is the follower return Hessian.
* **Practical failure mode:** Inverting an estimated return Hessian $\hat{A}$ directly via CG fails under finite-sample negative curvature (indefinite CG stops), while replacing $A$ purely with the positive-definite Fisher matrix $F$ introduces persistent curvature bias.
* **Generalized Hypergradient Estimator (GHE / Algorithm 1):**
  1. Use a **damped SPD pilot preconditioner** (e.g., Fisher $\tilde{F} + \delta I$) to solve $u = M \hat{b}$ safely (0% CG failures).
  2. Evaluate the residual $r = \hat{b} - \hat{A} u$ using an **unbiased, matrix-free return-Hessian vector product** ($\hat{A} u$ via $\gamma^t$-weighted Loaded DiCE — **never inverted!**) on an independent split / 2-fold cross-fit.
  3. Add a weighted second-order correction: $\hat{g}_\rho = \hat{a} + \hat{B} u + \rho \tilde{B} (M r)$, with a contraction guardrail on $\|r\| / \|\hat{b}\|$ (Theorem 5(i)) and optional out-of-fold adaptive $\hat{\rho}$ (Theorem 8).

---

## 2. Track 1: Controlled Theory Validation (Paper Sec. 5.1)
Verified against exact `float64` ground truth on two controlled MDPs: `finite_mdp` (exact enumeration) and continuous Gaussian `lqr` (exact Gauss-Hermite quadrature), 128 Monte Carlo trials per point.

* **Figures (Vector PDF + PNG):**
  * [ghe_validation_finite_mdp.pdf](results/track1/ghe_validation_finite_mdp.pdf) ([PNG](results/track1/ghe_validation_finite_mdp.png))
  * [ghe_validation_lqr.pdf](results/track1/ghe_validation_lqr.pdf) ([PNG](results/track1/ghe_validation_lqr.png))

### Headline Numbers for Slides
1. **Damping & Cross-Fitting — Sweep (a) (`delta=0.4`, `cond=1.0`):**
   * On `finite_mdp`, residual correction cuts bias (`0.0139 -> 0.0107`) and MSE (`0.000633 -> 0.000534`), and 2-fold cross-fitting (`ghe_cf_rho1`) cuts MSE further to **`0.000413`** (cosine **`0.9952`**).
2. **Undamped Plug-In Explosion — Sweep (b) (`N=1600`, Remark 2):**
   * On `lqr`, undamped full-sample plug-in (`plugin_undamped`) explodes to **MSE `9.95`** (cosine `0.098`), whereas damped split GHE keeps MSE at **`0.151`–`0.536`** (up to **66× lower MSE**).
3. **Bias–Variance Trade-Off & Adaptive $\hat{\rho}$ — Sweep (c) (`N=1200`, Theorem 8):**
   * `finite_mdp` (low noise): Oracle $\rho^* = 1.00$; out-of-fold cross-fit $\hat{\rho} = \mathbf{0.76}$ achieves lowest MSE (**`0.000713`** vs. `0.000925` at $\rho=0$ and `0.000804` at $\rho=1$).
   * `lqr` (high noise): Oracle $\rho^* = 0.07$; cross-fit $\hat{\rho} = \mathbf{0.35}$ automatically dials back correction, cutting MSE from `0.968` ($\rho=1$) down to **`0.358`**.
4. **Curvature Ablation — Sweep (d) (`N=1250`, Sec. 3.8 & Theorem 11) + High-$N$ LQR:**
   * On `lqr` ($N=1250$): `(Hessian, Hessian)` suffers **`95.31%` indefinite CG failures** (**MSE `45.28`**, cosine `0.031`).
   * Switching to `(Fisher unscaled, Hessian eval)` drops indefinite CG to **`0.00%`**, cutting MSE by **330×** to **`0.137`** (and down to **`0.00638`**, cosine **`0.958`** at $N=25{,}600$).
5. **Asymptotic Normality & 95% CI Coverage — Sweep (e) (`finite_mdp`, Theorem 10, $n=25{,}600$):**
   * Only `hessian_shrinking_rho1` ($\delta \sim m^{-1/2}, \rho=1$) maintains near-nominal 95% CI coverage (**`91.0%` coord / `90.6%` Wald**, bias `0.0014`).
   * Dropping residual correction (`rho=0`) degrades coverage to `78.9% / 67.2%`; Fisher-only pilot drops to `63.7% / 53.9%`; fixed damping collapses to **`32.0% / 2.3%`**.

---

## 3. Track 2B: Misaligned MuJoCo `cheetah` Co-Design (Paper Sec. 5.2)
Implemented inside `YanningDai/StackelbergPPO` (ICLR 2026) with a misaligned leader objective $J_L = J_F - 0.5 |c_{\text{ctrl}}| - 1.0 \cdot N_{\text{bodies}}$ (`epochs=30`, `retrain_epochs=10`, `seeds=[0,1,2]`, `min_batch_size=3000`, `guardrail=1.5`, `corr_limit=2.0`).

* **Figure & Data:**
  * [benchmark_cheetah_misaligned_30ep_3s.png](results/track2b/benchmark_cheetah_misaligned_30ep_3s.png)
  * [benchmark_cheetah_misaligned_30ep_3s.pdf](results/track2b/benchmark_cheetah_misaligned_30ep_3s.pdf)
  * [summary.csv](results/track2b/summary.csv)

| Method | Co-Design $J_L$ | Co-Design $J_F$ | Retrain $J_L$ | Bodies | Indef CG Stops | `\|\|r\|\|/\|\|b\|\|` | Guard % | $\bar{\rho}_{\text{eff}}$ | Train s/ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_only` (single-level) | 184.21 ± 11.97 | 191.21 | 151.75 ± 14.79 | 7.0 | 0 | — | — | 0.00 | 32.4 |
| `vanilla` (Stackelberg PPO) | **203.49 ± 9.65** | **209.82** | 155.11 ± 20.94 | 6.3 | 0 | — | — | 0.00 | 58.4 |
| `analytic_hess` (`fisher_correct=true`) | 187.26 ± 39.70 | 194.59 | **160.80 ± 16.23** | 7.3 | **827** | — | — | 0.00 | 52.5 |
| `ghe_rho0` (single-split, $\rho=0$) | 146.44 ± 9.50 | 152.44 | 142.58 ± 17.99 | 6.0 | **0** | 1.44 | 37% | 0.00 | 42.2 |
| **`ghe_mid`** (2-fold CF, $\rho=0.25$) | **174.36 ± 5.88** | 179.69 | 130.65 ± 18.17 | **5.3** | **0** | 1.43 | 54% | 0.17 | 57.8 |
| `ghe_cf` (2-fold CF, $\rho=1.0$) | 167.42 ± 7.10 | 175.76 | 113.47 ± 22.96 | 8.3 | **0** | 1.41 | 56% | 0.66 | 59.4 |
| `ghe_emp` (2-fold CF, adaptive $\hat{\rho}$) | 148.42 ± 9.31 | 155.42 | 136.75 ± **5.81** | 7.0 | **0** | 1.44 | 56% | 0.26 | 59.9 |

### Key Slide Talking Points & Honest Q&A Notes
1. **Direct answer to Stackelberg PPO's analytic-Hessian failure:** Inverting the analytic Hessian (`analytic_hess`) triggered **827 indefinite CG failures** across 3 seeds, inflating variance to **`±39.70`** (`144.3`–`240.1`) and losing `-16.2 J_L` vs. `vanilla`. Keeping Fisher in the inverse and using unbiased Loaded DiCE return-Hessian HVPs *only in the residual* eliminated CG failures (**`0` stops** across all 360 GHE epochs) at matched wall-clock cost (`57.8–59.9 s/ep` vs. `58.4 s/ep`).
2. **Bilevel beats single-level under misalignment:** `vanilla` beat `direct_only` on all 3 seeds (`203.5` vs. `184.2`, `+19.3 J_L`).
3. **Within the GHE family (exact 1-step/epoch parity), intermediate $\rho$ wins cleanly:** `ghe_mid` ($\rho=0.25$) outperformed both `ghe_rho0` (`+27.9 J_L`) and `ghe_cf` (`+6.9 J_L`) with the **lowest seed std (`±5.88`)** and **most minimal robots (`5.3` bodies: `[6, 6, 4]`)** of all 7 methods.
4. **Why `ghe_*` trailed `vanilla` in this v1 pass (next step — saved in `StackelbergPPO/GHE_FOLLOWUP.md`):**
   * `vanilla` runs `opt_num_epochs=10` PPO leader updates per epoch (~300 Adam steps), whereas v1 `_run_ghe_leader_step` ran **1** REINFORCE leader update per epoch (30 steps) and hit `91–99%` indirect clamping from a `20–28×` advantage-scale mismatch (`adapt_direct`), plus `||r||/||b|| ≈ 1.43` at `min_batch_size=3000` (~20 episodes/fold).
   * Follow-up fix is scoped to match PPO leader step count + advantage normalization (reusing the 3 completed baselines without rerunning them).
