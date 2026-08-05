# ROSpug — Isaac Lab Training Pipeline

Reinforcement learning locomotion pipeline for the **Hiwonder ROSpug** 12-DOF quadruped robot, running in **NVIDIA Isaac Lab (Isaac Sim 6.0.1)**.

This is the **Isaac Sim continuation** of the [`rospug-cpg-rl`](https://github.com/ChaitanyaParate/rospug-cpg-rl) project, which trained a CPG-RL policy in MuJoCo. Here, the same CPG architecture is ported to Isaac Lab for massively-parallel GPU training at 8,192 simultaneous environments, enabling faster iteration and a higher-quality sim-to-real transfer.

The policy uses the same **9-dim action space** from the original project:
- `Δthigh_amp[4]` — per-leg thigh amplitude modulation
- `Δhip_amp[4]` — per-leg lateral hip shift
- `α[1]` — continuous Trot↔Walk gait blending weight

---

## Influences from IEEE CASE 2025 Paper (2607.18135)

> **"End-to-End Reinforcement Learning for Quadruped Locomotion with Zero-Shot Sim-to-Real Transfer"**  
> Dowdy & Chagas Vaz, University of Louisville — published at IEEE CASE 2025.  
> Full PDF: `2607.18135v1.pdf` (in repo root)

This paper studies the same problem (RL locomotion on Isaac Sim → zero-shot real robot) applied to the Unitree Go1. The following design decisions in this repo were directly informed by its findings:

| What We Took | Where It Is | Detail |
|---|---|---|
| **Reward scales** | `rospug_env_cfg.py` | Their `dof_torques_l2 = −0.0005` confirms our initial `-2e-5` was 25× too weak, explaining early torque blowups. We have updated to `-0.0005` to match. |
| **Velocity reward weight** | `rospug_env_cfg.py` | `rew_scale_lin_vel_xy = 5.0` matches their `track_lin_vel_xy = 5.0`. Makes forward locomotion strongly dominant over all penalties. |
| **Base orientation penalty** | `rospug_env.py` | Their `base_orientation_l2 = −5.0` (on projected gravity XY) directly inspired our `rew_scale_base_orientation = −2.0`. Fixes nose-down pitching gait. |
| **Exponential velocity kernel** | `rospug_env.py` | `exp(−‖err‖² / 0.25)` — same functional form as their reward. Provides smooth gradient near zero error, unlike raw L2. |
| **4096 env baseline** | `rospug_env_cfg.py` | They used 4096 envs on an RTX 3090. We start at 4096 and scaled to 8192 on our RTX 3060 once GPU utilisation confirmed headroom. |
| **Domain randomization ranges** | `rospug_env_cfg.py` `EventCfg` | Friction range (0.4–1.1), mass scale (0.8–1.3), CoM offset (±0.025 m) taken from their Table I. |
| **Actuator-Net architecture** | `TRAINING_PLAN.md` Phase 4 | 3-layer MLP × 64 neurons, soft-sign activation, trained on `[q_err, qdot]` history → torque. Their most critical sim-to-real technique; planned for our Phase 4. |
| **No observation scaling** | `rospug_env.py` | Paper notes they do not scale observations (unlike most prior work). *Note: They paired this with explicit observation noise injection, which we currently lack (planned for DR).* |

**What we did NOT take (and why):**

| Feature | Paper | Our Approach | Reason |
|---|---|---|---|
| Feet air-time reward | +5.0 | Not needed | CPG oscillators output periodic lifting, though unmodeled 4-bar calf kinematics limit physical clearance guarantees. |
| Gait sync reward | +10.0 | Not needed | CPG phase coupling enforces trot/walk coordination |
| Foot clearance reward | +5.0 | Not needed | CPG calf amplitude handles ground clearance |
| 12D joint-position action | 12D raw positions | 9D CPG offsets | CPG-RL produces smoother, more natural gaits without gait-shaping reward engineering |
| Teacher-student pre-training | Used teacher network | Single policy | We avoid pre-training complexity by using the CPG as a structured prior |

---

## Architecture

```
Observation o_t (53D) ──► MLP π_θ [256 → 128 → 64] ──► Latent action a_t (9D)
                                                               │
                           ┌───────────────────────────────────┘
                           ▼
                   GPO Transformation: ã_t = βt · tanh(a_t / βt)
                           │
                           ▼
                   Hopf CPG (12 oscillators, Trot ⊕ Walk blend)
                           │
                           ▼
                   joint_pos_target q*_t (12D)
                           │
                           ▼
                   ImplicitActuator (kp=2.5, kd=0.5)*
                           │
                           ▼
                   ROSpug USD (pug_v5.usd)
```

*⚠️ **Architecture Note:** Visual CPG-RL used an LSTM(512)→FC(256)→FC(128). This repo uses a memoryless MLP — a deliberate simplification that drops temporal CPG state modulation.*

*⚠️ **Actuator Note:** `kp=2.5, kd=0.5` are unvalidated placeholders not derived from the 0.029s Bode timeconst. Validation is pending the Actuator-Net (Phase 4).*

---

## CPG Dynamics

The CPG controller uses the **Hopf oscillator** formulation. Each leg `i` has a 2D state `(x_i, y_i)` governed by:

$$\dot{x}_i = (\mu^2 - r_i^2)x_i - \omega y_i$$
$$\dot{y}_i = (\mu^2 - r_i^2)y_i + \omega x_i$$

where $r_i = \sqrt{x_i^2 + y_i^2}$ is the oscillator amplitude, $\mu$ is the target amplitude, and $\omega$ is the angular frequency. The oscillator converges to a limit cycle of radius $\mu$ at angular frequency $\omega$.

The **joint position target** is computed from the CPG phase $\theta_i = \text{atan2}(y_i, x_i)$:

$$q^*_{\text{thigh},i} = \sigma_i^t \cdot (A^t_i \sin(\theta_i) + \Delta_{\text{thigh}})$$
$$q^*_{\text{hip},i} = \sigma_i^h \cdot \Delta_{\text{hip},i} \cdot \theta_{\text{hip},i}$$
$$q^*_{\text{calf},i} = \sigma_i^c \cdot A^c \sin(\pi(d_f - 0.5))$$

where $\sigma_i^{t,h,c} \in \{-1, +1\}$ are per-leg sign conventions, $A^t_i = A^t_{\text{base}} + \delta_{\text{thigh},i} \cdot 0.25$ is the policy-modulated thigh amplitude, and $d_f \in [0.6, 0.75]$ is the duty factor computed from commanded forward velocity.

**Gait blending:** Two CPG banks run in parallel (Trot `gait_id=1`, Walk `gait_id=3`). The policy blends their outputs via $\alpha$:

$$q^*_t = \alpha \cdot q^*_{\text{trot}} + (1 - \alpha) \cdot q^*_{\text{walk}}, \quad \alpha = \frac{a_9 + 1}{2} \in [0, 1]$$

> ⚠️ *This reintroduces discrete gait identities rather than a continuous duty-factor formulation (original design intent). See Architecture Note.*

### How the Policy Controls Locomotion

1. **Trot vs. Walk ($\alpha$):** Both CPGs run continuously. The 9th network output $a_9 \in [-1,1]$ is mapped to $\alpha \in [0,1]$ and linearly blends the two gait targets.
2. **Forward/Backward ($\delta_{\text{thigh}}$):** Actions $a_{1:4}$ modulate per-leg thigh amplitude $A^t_i$. Negative $\delta_{\text{thigh}}$ during stance phase generates backward ground reaction force, propelling the body backward.
3. **Turning ($\delta_{\text{hip}}$):** Actions $a_{5:8}$ apply asymmetric lateral hip offsets (e.g., abducting right legs, adducting left) to generate yaw torque about the body's vertical axis.

---

## Policy Optimization

### PPO Objective

The policy is trained with Proximal Policy Optimization (PPO). The clipped surrogate objective is:

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) \hat{A}_t,\ \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon) \hat{A}_t \right) \right]$$

where $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$ is the importance sampling ratio, $\hat{A}_t$ is the GAE advantage estimate, and $\varepsilon = 0.2$ is the clip threshold.

Advantage estimates use Generalized Advantage Estimation (GAE):

$$\hat{A}_t = \sum_{k=0}^{\infty} (\gamma \lambda)^k \delta_{t+k}, \quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

with $\gamma = 0.99$ (discount) and $\lambda = 0.95$ (GAE parameter).

The adaptive learning rate schedule targets $D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta) \approx d^{\text{targ}} = 0.005$ each update, scaling $\eta$ up or down to maintain the trust region.

### GPO Action Space Growth

To prevent Gaussian policy tail explosions (NaN crash at iter 625, `action_std = 0.99`), we implement **Growing Policy Optimization** (GPO) from [Zhang et al.].

Instead of directly executing raw network output $a_t$, GPO applies a smooth, time-dependent transformation:

$$\tilde{a}_t = \beta_t \cdot \tanh\!\left(\frac{a_t}{\beta_t}\right)$$

where $\beta_t = a_{\text{limit}} \cdot f(t)$ is a monotonically increasing **Gompertz growth function**:

$$\beta_t = \beta_{\min} + (\beta_{\max} - \beta_{\min}) \cdot e^{-e^{-k(t/T - t_0)}}$$

with parameters $\beta_{\min} = 0.1$, $\beta_{\max} = 1.0$, $k = 6$, $t_0 = 0.4$, $T = 4000$ iterations.

**Properties proven in the paper:**
- **Gradient variance bound:** $\text{Var}[g_t] \leq c \beta_t^2$ — restricting $\beta_t$ early reduces gradient noise quadratically.
- **Early convergence:** After $T_1$ steps, GPO satisfies $\mathbb{E}\|\theta_{T_1} - \theta^*\|^2 \leq \varepsilon^2 + \frac{\eta c}{\mu}\beta_{T_1}^2 < \varepsilon^2 + \frac{\eta c}{\mu}\beta_{\max}^2$ — strictly tighter than fixed-range PPO.
- **Asymptotic dominance:** $\liminf_{t\to\infty} \mathbb{E}[J(\theta_t)] \geq \liminf_{t\to\infty} \mathbb{E}[J(\bar{\theta}_t)]$ — GPO matches or exceeds standard PPO at convergence.
- **Structural equivalence:** The importance sampling ratio under GPO satisfies $r_t^{\text{GPO}}(\theta) = r_t^{\text{PPO}}(\theta)$ — PPO's update rule is preserved up to a change of variables.

As $\beta_t \to \beta_{\max}$, the transformation recovers standard PPO. For $|a/\beta_t| \ll 1$, it operates in a near-linear regime $\tilde{a} \approx a$.

---

## Key Differences from rospug-cpg-rl (MuJoCo)

| Feature | MuJoCo (rospug-cpg-rl) | Isaac Lab (this repo) |
|---|---|---|
| Simulator | MuJoCo / MJX | NVIDIA Isaac Sim (PhysX 5) |
| Parallel envs | 64 (MJX on Kaggle T4) | **8,192** (RTX 3060) |
| Steps/sec | ~200k | **~65,000** |
| Training time | ~3 hours / 10M steps | **~50 min / 196M steps** |
| Policy format | `.zip` (Stable-Baselines3) | `.pt` (RSL-RL / PyTorch) |
| Command scope | Fixed forward (≤0.40 m/s) | Randomized omnidirectional |
| Actuator model | Unvalidated low-pass filter | ImplicitActuatorCfg (unvalidated gains) → Actuator-Net (blocked) |

---

## Hardware

| Component | Spec |
|---|---|
| **Robot** | Hiwonder ROSpug (12-DOF quadruped, 1.65 kg)* <br>* *Note: Battery inclusion in this weight is ambiguous and requires physical verification.* |
| **Servos** | 12× HTS-30HS — 2.94 N·m stall @ 12V, 10.47 rad/s no-load |
| **Power** | 11.1V 3S LiPo |
| **Onboard compute** | Jetson Nano, Ubuntu 18.04, ROS Melodic |
| **USD asset** | `/home/chaitanya/robots/pug_v5.usd` |
| **Training GPU** | NVIDIA RTX 3060 (12 GB VRAM) |

---

## Quick Start

### Installation

```bash
# Install Isaac Lab first: https://isaac-sim.github.io/IsaacLab/

# Clone this repo
git clone https://github.com/ChaitanyaParate/rospug
cd rospug

# Install the rospug package in editable mode
/home/chaitanya/isaacsim-env/bin/python -m pip install -e source/rospug
```

### Train

```bash
# Train from scratch (8192 envs, 1000 iterations)
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/train.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=8192 \
    --max_iterations=1000

# Resume from latest checkpoint
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/train.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=8192 \
    --max_iterations=2000 \
    --resume

# Resume from specific checkpoint
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/train.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=8192 \
    --max_iterations=2000 \
    --checkpoint logs/rsl_rl/rospug_cpg_rl/<timestamp>/model_999.pt
```

### Play / Visualize

```bash
# Watch the trained robot (4 envs, live Omniverse window)
/home/chaitanya/isaacsim-env/bin/python scripts/rsl_rl/play.py \
    --task=Template-Rospug-Direct-v0 \
    --num_envs=4 \
    --viz kit
```

---

## Repository Structure

```
rospug/
├── README.md                        # This file
├── TRAINING_PLAN.md                 # Detailed phase-by-phase training roadmap
├── GIT_WORKFLOW.md                  # Branch / push workflow reference
├── Isaac Sim-to-Real: Reinforcement Learning based Locomotion forQuadrupeds.pdf
├── pyproject.toml                   # Project metadata
├── scripts/
│   ├── rsl_rl/
│   │   ├── train.py                 # Main training entry point
│   │   └── play.py                  # Policy playback / visualiser
│   ├── list_envs.py                 # Lists all registered task names
│   ├── zero_agent.py                # Sanity check: zero-action agent
│   └── random_agent.py              # Sanity check: random-action agent
├── logs/
│   └── rsl_rl/rospug_cpg_rl/       # Training checkpoints (model_N.pt)
└── source/rospug/rospug/
    ├── robots/
    │   ├── rospug.py                # ArticulationCfg (USD path, PD gains, init state)
    │   ├── cpg.py                   # VectorizedCPGController + gait definitions
    │   └── __init__.py
    └── tasks/direct/rospug/
        ├── agents/
        │   └── rsl_rl_ppo_cfg.py    # PPO hyperparameters & MLP architecture (256→128→64)
        ├── rospug_env.py            # DirectRLEnv (step, rewards, observations, resets)
        ├── rospug_env_cfg.py        # All config: reward scales, DR stages, num_envs
        └── __init__.py              # Task registration (Template-Rospug-Direct-v0)
```

---

## Observation Space (53D)

The observation vector $o_t \in \mathbb{R}^{53}$ is defined as:

$$o_t = \left[ v^{\text{cmd}},\ v^{\text{lin}}_b,\ \omega^{\text{ang}}_b,\ g_b,\ (q - q_0),\ \dot{q},\ a_{t-1},\ \sin(\phi),\ \cos(\phi) \right]$$

| Term | Symbol | Dims | Source |
|---|---|---|---|
| Velocity command | $v^{\text{cmd}} = [v_x, v_y, \omega_z]$ | 3 | `cfg.velocity_command` |
| Root linear velocity (body frame) | $v^{\text{lin}}_b$ | 3 | `root_lin_vel_b` |
| Root angular velocity (body frame) | $\omega^{\text{ang}}_b$ | 3 | `root_ang_vel_b` |
| Projected gravity (body frame) | $g_b = R_b^\top [0, 0, -1]$ | 3 | `projected_gravity_b` |
| Joint positions (relative to default) | $q - q_0$ | 12 | `joint_pos - default_joint_pos` |
| Joint velocities | $\dot{q}$ | 12 | `joint_vel` |
| Previous actions | $a_{t-1}$ | 9 | `self.previous_actions` |
| CPG phase sin | $\sin(\phi_i)$, $i=1..4$ | 4 | `sin(atan2(y, x))` |
| CPG phase cos | $\cos(\phi_i)$, $i=1..4$ | 4 | `cos(atan2(y, x))` |

No observation normalization is applied during training (following Dowdy & Chagas Vaz, 2025). ⚠️ *Their implementation paired this with explicit observation noise injection; ours currently does not, which may reduce robustness.*

---

## Reward Function

The total reward at each timestep is:

$$r_t = \sum_k w_k \cdot r_k(s_t, a_t)$$

where each term $r_k$ is defined as:

| Term | Weight $w_k$ | Formula $r_k$ | Purpose |
|---|---|---|---|
| `lin_vel_xy` | $+5.0$ | $\exp\!\left(-\frac{\|v^{\text{lin}}_{xy} - v^{\text{cmd}}_{xy}\|^2}{0.25}\right)$ | Track commanded XY velocity |
| `ang_vel_z` | $+0.5$ | $\exp\!\left(-\frac{(\omega_z - \omega^{\text{cmd}}_z)^2}{0.25}\right)$ | Track commanded yaw rate |
| `base_height` | $+1.0$ | $\exp\!\left(-\frac{(h - 0.22)^2}{0.005}\right)$ | Maintain 0.22 m standing height |
| `alive` | $+0.1$ | $1$ (per timestep survived) | Encourage episode length |
| `base_orientation` | $-2.0$ | $\|g_{b,xy}\|^2$ | Penalize pitch/roll tilt |
| `joint_deviation` | $-0.5$ | $\|q - q_0\|^2$ | Stay near nominal configuration |
| `action_rate` | $-0.01$ | $\|a_t - a_{t-1}\|^2$ | Smooth actions between timesteps |
| `torque` | $-0.0005$ | $\sum_j \tau_j^2$ | Penalize total joint effort |
| `calf_torque` | $-0.01$ | $\sum_j (k_p (q^*_{\text{calf},j} - q_{\text{calf},j}))^2$ | Prevent calf hyperextension |
| `terminated` | $-1.0$ | $\mathbb{1}[\text{fall}]$ | Penalty on fall termination |

**Termination condition:** Episode terminates if $|\phi_{\text{roll}}| > 0.436$ rad or $|\phi_{\text{pitch}}| > 0.436$ rad (±25°), as measured by $\|g_{b,xy}\|$, OR if the episode exceeds 600 steps (20 seconds at 30 Hz).

**Torque penalty calibration:** At maximum HTS-30HS stall torque (2.94 N·m) across all 12 joints:
$$|w_{\text{torque}}| \cdot \sum_j \tau_{\max}^2 = 0.0005 \times 12 \times 2.94^2 \approx 51.8 \text{ pts}$$
This is commensurate with the velocity tracking reward (+5.0), making it visible to the PPO gradient. The previous value of $-2\times10^{-5}$ produced a maximum penalty of only 0.002 pts — invisible to the optimizer.

**Termination condition:** Roll or pitch exceeds 0.436 rad (±25°) as measured by projected gravity, OR episode length exceeds 600 steps (20 seconds).

---

## Training History

| Run | Envs | Iters | Key Change | Final Reward | Episode Len |
|---|---|---|---|---|---|
| Run 1 | 4096 | 500 | Baseline (**broken** — upside-down spawn) | ~844 (invalid) | 599 |
| Run 2 | 4096 | 500 | Quaternion fix (`x,y,z,w` convention) | ~1148 | 599 |
| Run 3 | 8192 | 1000 | Height reward, alive=0.1, vel=5.0 | ~771 | 599 |
| Run 4 | 8192 | 1000+ | **Phase 1:** Orientation + joint deviation penalties | ~1600 | 570 |
| Run 5 | 4096 | 1127 | **Phase 2 (diverged):** vx up to 1.5 m/s + stiffness 2.0 — policy collapsed | — | — |
| Run 6 | 8192 | ~110 | **Phase 2 (diverged again):** vx to 0.8, stiffness 2.5 — torque penalty still invisible | — | — |
| Run 7 | 8192 | 625  | **Phase 2 + Torque penalty `-0.0005`.** Crashed due to Gaussian tail explosion. | ~2377 | 599 |
| Run 8 | 8192 | 2866 | **GPO + `desired_kl=0.005`.** Policy fossilized due to tight KL. | ~1461 | 599 |
| Run 9 | 8192 | ~715 | **GPO speedup + KL relaxed + `BACK_THIGH_OFFSET`.** Still standing — pitch feedback sign was inverted. | ~846 | ~275 |
| Run 10 | 8192 | ~715 | **Pitch correction sign fix.** Still not walking forward — `JOINT_IDX` mismatch found. | ~846 | ~275 |
| **Run 11** | 8192 | **4000 (Active)** | **Critical: all joint indices corrected. First run with correct CPG→joint routing.** | **TBD** | **TBD** |

---

### Run-by-Run Diagnostic Notes

**Runs 2 → 3 (reward dropped 1148 → 771):** Not a regression. Run 3 removed ~540 "free" points from the `alive` bonus (1.0 → 0.1). The robots in Run 3 were walking better — the reward scale was simply more honest.

**Run 4 (Phase 1 completion):**
- **What changed:** Added `base_orientation` and `joint_deviation` penalties.
- **Why:** Without orientation penalty, the robot would slam its nose forward for extra speed. Without joint deviation penalty, legs drifted into extreme positions wasting energy.
- **Result:** Stable forward walk at episode_length ~570. Run diverged at the end because it was resumed from a checkpoint mid-training, causing the Critic to see a shifted reward landscape.
- **Checkpoint:** `/home/chaitanya/rospug/logs/rsl_rl/rospug_cpg_rl/2026-08-04_13-50-15`

**Run 5 (Phase 2 Divergence #1):**
- **What changed:** Added random velocity commands (`vx` ∈ [-0.5, 1.5]) + lowered stiffness to 2.0.
- **Root cause of divergence:** 1.5 m/s is physically impossible with `stiffness=2.0`. The soft joints buckled under the robot's own weight at sprint speed, causing rapid repeated falls. The Critic could not predict the chaotic reward, so `value_loss` spiked to 75+, `action_std` inflated to 0.91, and the PPO policy began random thrashing.
- **Fix:** Reduce `vx` max to 0.8 m/s and raise `stiffness` to 2.5.

**Run 6 (Phase 2 Divergence #2):**
- **What changed:** Applied Run 5 fix (vx=0.8, stiffness=2.5). Run started stable but training was killed.
- **Root cause identified during review:** The `rew_scale_torque = -2e-5` was mathematically invisible to the gradient. At maximum HTS-30HS stall torque (2.94 N·m across 12 joints), the maximum penalty was `2.94² × 12 × 2e-5 = 0.002 points`. The velocity tracking reward was +5.0 points, meaning the PPO gradient could gain 2500× more by tracking velocity than it could ever lose from wasting energy. The robot was pinning motors to maximum torque routinely because it was essentially free.
- **Fix:** Correct `rew_scale_torque` to `-0.0005` to match the IEEE CASE 2025 paper's actual value.

**Run 7 (Phase 2 + Corrected Torque Penalty):**
- **What changed:** Applied the corrected torque penalty (`-0.0005`).
- **Result:** Excellent early convergence. At iter 242, value loss collapsed to 6.56, reward climbed to 2131. However, at iteration 625, the run **crashed with a PhysX NaN**. 
- **Root cause:** The Gaussian policy's `action_std` inflated to 0.99. A catastrophic 4–5σ tail sample requested an impossible joint position, causing PhysX to blow up. This revealed a structural fragility in unbounded Gaussian policies.

**Run 8 (GPO + NaN Guard + tight KL):**
- **What changed:** Implemented **Growing Policy Optimization (GPO)** via a smooth Gompertz `tanh` bounding schedule, added a hard clamp `[-3.0, 3.0]` as a backstop, and tightened `desired_kl` from 0.01 to 0.005 to aggressively prevent `action_std` inflation.
- **Result:** The run was perfectly stable, but the reward plateaued at ~1461. 
- **Root cause:** **Premature Convergence (Exploration Starvation)**. The tight `desired_kl=0.005` caused `action_std` to collapse to 0.21 while the GPO gate was still heavily restricted (early iterations). The policy essentially fossilized on a small, safe walking gait. Once the GPO gate finally opened, the policy lacked the exploration noise to realize it could move faster.

**Run 9 (GPO Speedup + CPG Geometry Fix):**
- **What changed:**
  1. **`BACK_THIGH_OFFSET = -0.10`**: Rear knees were scraping the ground because back legs had no baseline thigh offset (unlike front legs with `FRONT_THIGH_OFFSET = 0.15`).
  2. **Relaxed KL to 0.01**: Restored exploration bandwidth. GPO `tanh` bounds are sufficient for NaN safety.
  3. **Faster Gompertz schedule** ($k=4, t_0=0.25$): Action space reaches ~80% capacity by iteration 1000 instead of 1600.
- **Result:** Robot stood level, but still not walking forward. `episode_length ~275`, reward ~846.
- **Root cause:** The CPG pitch-correction feedback had **inverted signs**, causing the robot to activate positive feedback. A nose-up tilt made the front legs *longer* and rear legs *shorter*, compounding the tilt rather than correcting it.

**Run 10 (Pitch Feedback Sign Fix):**
- **What changed:** Reversed the pitch compensation signs in `_cpg_to_joints`. Front legs now subtract pitch correction; rear legs add it. This creates the correct restoring force.
- **Result:** Robot stood level and no longer collapsed to knees. But still not walking forward — only troting in place or moving very slowly even in `play.py`.
- **Root cause (final):** The **CPG-to-joint index mapping** (`IDX`) was broken. Isaac Lab sorts joints by *type* across the whole robot (all hips → all thighs → all calves), but `IDX` assumed a *per-leg* ordering (lf_hip, lf_thigh, lf_calf, lb_hip…). This meant the thigh commands were going to hip joints, calf commands to thigh joints, and so on — a complete wiring mismatch.

**Run 11 (Current — The First Correctly-Wired Run):**
- **What changed:**
  1. **`JOINT_IDX` added to `cpg.py`**: A new dictionary maps each leg's hip/thigh/calf to the correct Isaac Lab joint index: `lf=(0,4,8)`, `lb=(1,5,9)`, `rf=(2,6,10)`, `rb=(3,7,11)`.
  2. **`_cpg_to_joints` decoupled read/write**: The function now reads from `IDX` (CPG internal state, leg-first) and writes to `JOINT_IDX` (simulation joint targets, type-grouped). These are now separate operations.
  3. **`CALF_IDX` in rewards fixed**: The calf torque penalty was also using the old CPG-internal indices `[2, 5, 8, 11]` (which indexed hip and thigh joints), corrected to `[8, 9, 10, 11]` (the actual calf joint indices).
  4. **`play.py` velocity command**: Default `velocity_command` changed from 1.0 m/s (out-of-distribution) to 0.6 m/s (within training range). Velocity command randomization is now bypassed in `play.py` so the robot consistently tracks one command.
- **This is the first run in the project history where CPG outputs are routed to the correct physical joints.**

---

## Domain Randomization Stages

Controlled by `DR_STAGE` constant at the top of `rospug_env_cfg.py`. Advance only after the policy demonstrates stable locomotion at the current stage.

| Stage | What's Randomized | Status |
|---|---|---|
| 0 | Nothing (flat ground, fixed gains) | ✅ Current |
| 1 | Ground friction (0.4–1.1) | 🔲 Planned |
| 2 | Actuator gains ±25% (log-uniform) | 🔲 Planned |
| 3 | Link mass (0.8–1.3 scale) + push perturbations | 🔲 Blocked (verify mass dist. first) |
| 4 | Joint friction (0.02–0.08) + armature | 🔲 Planned |

---

## Project Status

| Milestone | Status |
|---|---|
| USD asset pipeline (URDF → USD) | ✅ Done |
| Isaac Lab environment setup | ✅ Done |
| CPG controller (Hopf, 12 oscillators, Trot + Walk) | ✅ Done |
| PhysX GPU buffer OOM fix | ✅ Done |
| Quaternion convention bug fix (x,y,z,w) | ✅ Done |
| Stable training at 8192 envs (~65k steps/s) | ✅ Done |
| Velocity tracking reward (exponential kernel) | ✅ Done |
| Base height reward (0.22 m target) | ✅ Done |
| **Phase 1: Orientation + joint deviation penalties** | ✅ Done |
| **Phase 2: Command randomization (omnidirectional)** | ✅ Done |
| **GPO action bounding (NaN prevention)** | ✅ Done |
| **CPG→Joint index mismatch fix** (`JOINT_IDX`) | ✅ Done (Run 11) |
| **Pitch feedback sign fix** | ✅ Done (Run 10) |
| **Calf torque penalty index fix** | ✅ Done (Run 11) |
| DR Stage 1: Ground friction | 🔲 Planned |
| DR Stage 2: Actuator gain randomization | 🔲 Planned |
| DR Stage 3: Mass + push perturbations | 🔲 Planned |
| DR Stage 4: Joint friction + armature | 🔲 Planned |
| Actuator-Net (data-driven motor model) | 🔲 Blocked (needs HW data) |
| ONNX policy export | 🔲 Planned |
| Hardware deployment (Jetson Nano) | 🔲 Planned |

---

## Key References

| Resource | Purpose |
|---|---|
| [`rospug-cpg-rl`](https://github.com/ChaitanyaParate/rospug-cpg-rl) | Original MuJoCo CPG-RL pipeline — predecessor to this repo |
| `Isaac Sim-to-Real: Reinforcement Learning based Locomotion forQuadrupeds.pdf` | IEEE CASE 2025 — End-to-end RL locomotion on Isaac Sim (Unitree Go1, zero-shot sim-to-real) |
| `GPO: Growing Policy Optimization for Legged Robot.pdf` | GPO framework used to prevent action-space NaNs and stabilize early exploration |
| `Revisiting Design Choices in Proximal Policy Optimization.pdf` | PPO implementation details (clipping, value function, normalization) |
| [Visual CPG-RL](https://arxiv.org/abs/2212.14400) | PMTG architecture — RL modulating CPG setpoints |
| [SYNLOCO](https://arxiv.org/abs/2310.06606) | CPG + RL hybrid locomotion framework |
| [Isaac Lab Docs](https://isaac-sim.github.io/IsaacLab/) | Official documentation |
| [Hiwonder ROSpug Wiki](https://wiki.hiwonder.com/projects/ROSPug/en/latest/) | Physical robot documentation |

---

## Hardware Characterisation (from rospug-cpg-rl)

> Full dataset: [`rospug-cpg-rl/src/pug_bringup/scripts/hw_characterisation.json`](https://github.com/ChaitanyaParate/rospug-cpg-rl)

| Metric | Value | RL Impact |
|---|---|---|
| Servo stall torque | 2.94 N·m @ 12V | Isaac Lab effort limit |
| Servo bandwidth (−3 dB Bode) | **5.5 Hz** | CPG frequency cap |
| Calf backlash | 0.00168 rad (8× hip/thigh) | Key sim-to-real gap |
| IMU Y-axis accel bias | +0.589 m/s² (**anomalously high**) | Investigate before EKF |
| Servo RTT (mean) | 21.0 ms | Actuator-net latency modelling |
| Jetson Nano inference rate | ~49–51 Hz | Deployment loop rate |