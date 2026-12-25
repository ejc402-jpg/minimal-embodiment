# Minimal Embodiment: Differentiable Morphology & Control Co-Design Specification

## 1. Objective
Minimal Embodiment investigates **gradient-based co-design of robot morphology ($\phi$) and control policies ($\theta$)** using differentiable physics in **MuJoCo MJX** (`mujoco-mjx` + JAX). Rather than treating morphology as a black-box hyperparameter searched purely via evolutionary methods, we propagate gradients analytically through multi-step rigid-body rollouts and compare:
- **Approach A — Joint First-Order Co-Design (`joint`)**: Simultaneous gradient descent on $(\theta, z)$ over a shared differentiable rollout objective.
- **Approach B — Morphology-Aware Amortized Policies (`MorphConditionedPolicy`, `HypernetPolicy`)**: Policies conditioned on morphology $\phi$ directly (B1) or via hypernetwork weight generation (B2), preparing for multi-morphology generalization and faster inner adaptation.
- **Approach C — Unrolled Bilevel Co-Design (`bilevel`)**: Outer optimization over morphology $z$ by differentiating through $K$ inner policy SGD updates $\theta_K(z)$ (hypergradient $\nabla_z \mathcal{L}(\theta_K(z), \phi(z))$).
- **Derivative-Free Baseline (`cma_es`)**: Outer morphology search using `evosax.algorithms.CMA_ES` paired with inner policy optimization.

---

## 2. Mathematical Formulation

### 2.1 Bounded Morphology Parameterization
Physical morphology parameters $\phi \in [\phi_{\text{low}}, \phi_{\text{high}}] \subset \mathbb{R}^{d_\phi}$ are parameterized by unconstrained variables $z \in \mathbb{R}^{d_\phi}$:
$$\phi = \text{decode}(z) = \phi_{\text{low}} + (\phi_{\text{high}} - \phi_{\text{low}}) \odot \sigma(z)$$
$$z = \text{encode}(\phi) = \log\!\left(\frac{u}{1 - u}\right), \quad u = \text{clip}\!\left(\frac{\phi - \phi_{\text{low}}}{\phi_{\text{high}} - \phi_{\text{low}}}, \epsilon, 1-\epsilon\right)$$
where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the logistic sigmoid. This guarantees strict admissibility ($\phi_{\text{low}} < \phi < \phi_{\text{high}}$) with smooth, non-zero gradients throughout the interior.

### 2.2 Analytic Rigid-Body Cylinder Inertia
Each link is modeled as a uniform solid cylinder of length $L > 0$, radius $r > 0$, and density $\rho > 0$ aligned along its body's local $z$-axis (MuJoCo's native cylinder orientation):
$$m = \rho \pi r^2 L$$
$$I_\perp = \frac{1}{12} m (3 r^2 + L^2), \qquad I_\parallel = \frac{1}{2} m r^2$$
$$\mathbf{I}_{\text{diag}} = (I_\perp, I_\perp, I_\parallel)$$
Because `<inertial>` frames are aligned with the body frame (`body_iquat = [1, 0, 0, 0]`), updating `body_mass`, `body_inertia`, `body_ipos`, `body_pos`, `geom_pos`, `geom_size`, and `site_pos` via `mjx_model.replace(...)` maintains full kinematic and dynamic consistency during `mjx.step`.

### 2.3 Week 1 Benchmark Environment: Planar Two-Link Reaching Arm (`two_link`)
- **Geometry**: Two planar links hinged about the $y$-axis (`axis="0 1 0"`) in the $x\text{-}z$ plane, hanging along $-z$ at zero joint angles.
- **Morphology Vector ($\phi \in \mathbb{R}^4$)**:
  $$\phi = (L_1, L_2, r_1, r_2)$$
  with default bounds $L_i \in [0.15, 0.85]\,\text{m}$, $r_i \in [0.015, 0.08]\,\text{m}$.
- **State & Observation**:
  - Joint positions $q \in \mathbb{R}^2$, joint velocities $\dot{q} \in \mathbb{R}^2$, end-effector position $p_{\text{ee}} \in \mathbb{R}^2$ ($x, z$), target position $p^* \in \mathbb{R}^2$ ($x, z$), and displacement $p^* - p_{\text{ee}} \in \mathbb{R}^2$.
  - Total observation dimension: $d_{\text{obs}} = 10$ (or augmented with $\phi$ for B1).
- **Action**: Joint motor torques $u \in [-1, 1]^2$ scaled by actuator gear.
- **Differentiable Loss** over a batch of $B$ randomized target points $p^*_b$ and rollout horizon $T$:
  $$\mathcal{L}(\theta, z) = \frac{1}{B} \sum_{b=1}^{B} \left[ \frac{1}{T} \sum_{t=1}^{T} \left( \|p_{\text{ee},t}^{(b)} - p_b^*\|_2^2 + w_u \|u_t^{(b)}\|_2^2 \right) + w_{\text{term}} \|p_{\text{ee},T}^{(b)} - p_b^*\|_2^2 \right] + w_m \sum_{i=1}^{2} m_i(\phi)$$
  The mild mass regularization $w_m$ encourages minimal-embodiment designs that reach targets without unnecessary link bulk.

---

## 3. Policy Architectures (`src/minimal_embodiment/algos/policies.py`)
All policies use `flax.linen` and output bounded continuous actions via `tanh`:
1. **`MLPPolicy`** (Approaches A & C): 2 hidden layers of width 64 with `tanh` activations, mapping $o_t \mapsto u_t \in (-1, 1)^{d_u}$.
2. **`MorphConditionedPolicy`** (Approach B1): Concatenates $(o_t, \phi)$ (or normalized $\phi$) and passes through a 2x64 `tanh` MLP.
3. **`HypernetPolicy`** (Approach B2): A hypernetwork MLP maps morphology $\phi$ into the weights and biases of a target policy network (2-layer `tanh` MLP) that maps $o_t \mapsto u_t$.

---

## 4. Optimization Algorithms (`src/minimal_embodiment/algos/optimizers.py`)
1. **Batched Differentiable Rollout (`make_rollout_loss`)**: Uses `jax.vmap` over batch targets and `jax.lax.scan` over $T$ physics steps with `mjx.step`.
2. **Joint Co-Design (`make_joint_step`)**: Single `jax.value_and_grad(loss_fn, argnums=(0, 1))` updating both $\theta$ and $z$ with Optax optimizers.
3. **Unrolled Bilevel Co-Design (`make_unrolled_bilevel_step`)**:
   - Inner loop: Starting from $\theta_0$, unroll $K$ inner SGD steps $\theta_{k+1} = \theta_k - \alpha_{\text{in}} \text{clip}(\nabla_\theta \mathcal{L}_{\text{in}}(\theta_k, z))$ via `jax.lax.scan`.
   - Outer objective: $F(z) = \mathcal{L}_{\text{out}}(\theta_K(z), z)$.
   - Outer update: Differentiate $F(z)$ w.r.t. $z$ via reverse-mode AD through the unrolled inner loop (`jax.value_and_grad`), updating $z$ with an outer Optax optimizer.
4. **CMA-ES Baseline (`run_cma_es_baseline`)**: Uses `evosax.algorithms.CMA_ES` over $z \in \mathbb{R}^{d_\phi}$, evaluating each candidate morphology's inner-adapted loss $\mathcal{L}_{\text{out}}(\theta_K(z), z)$ without morphology gradients.

---

## 5. MJX Autodiff Caveats & Week 1 Verification Gate
- **Why `solver="Newton" iterations="1"`?**
  MJX's iterative constraint solvers (`iterations > 1`) internally dispatch `jax.lax.while_loop`, which does **not** support reverse-mode automatic differentiation (`jax.grad`) in JAX. For contact-free linkages such as `TWO_LINK_XML`, setting `solver="Newton" iterations="1" timestep="0.01"` runs a single fixed step without a dynamic `while_loop`, yielding exact reverse-mode gradients through `mjx.step`.
- **Week 1 Gate (`scripts/verify_grads.py`)**:
  - Compares analytical `jax.grad` against central finite differences ($\epsilon = 10^{-4}$) for:
    1. Direct morphology gradient $\frac{\partial \mathcal{L}}{\partial z}$
    2. Unrolled $K=5$ bilevel hypergradient $\frac{\partial F}{\partial z}$
  - **Pass Criterion**: Cosine similarity $> 0.999$ for both gradients and small max absolute error.

---

## 6. Roadmap
- **Week 1 (Current)**: Contact-free `TwoLinkArm`, analytic morphology transforms, MLP / MorphConditioned / Hypernet policies, Joint + Unrolled Bilevel + CMA-ES optimizers, gradient verification gate, experiment CLI & visualization.
- **Week 2**: Smooth contact physics and soft-contact tuning in MJX; transition to planar **Hopper** morphology co-design (torso/thigh/leg/foot lengths & radii) with implicit differentiation / IFT vs. truncated unrolling.
- **Week 3**: **HalfCheetah** multi-segment co-design, amortizing inner adaptation with `MorphConditionedPolicy` (B1) and `HypernetPolicy` (B2).
- **Week 4**: 3D **Ant** quadrupedal co-design, Pareto frontiers (task performance vs. total mass / energy), and full empirical benchmark across Approaches A, B1, B2, C, and CMA-ES.
