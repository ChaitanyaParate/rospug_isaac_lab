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
Observation (53D) ──► MLP [256 → 128 → 64] ──► Action (9D)
                                                      │
                               ┌──────────────────────┘
                               ▼
                        Hopf CPG (12 oscillators)
                               │
                               ▼
                    joint_pos_target (12D)
                               │
                               ▼
                    ImplicitActuator (kp=2.5, kd=0.5)*
                               │
                               ▼
                    ROSpug USD (pug_v5.usd)
```

*⚠️ **Architecture Note:** Visual CPG-RL used an LSTM(512)→FC(256)→FC(128). This repo currently uses a memoryless MLP. This is a deliberate simplification for initial integration but drops the policy's ability to modulate CPG state over time.*

*⚠️ **Actuator Note:** The `kp=2.5, kd=0.5` gains are unvalidated placeholders. They are not derived from the 0.029s Bode timeconst. Validation is pending the Actuator-Net.*

The **Hopf CPG** runs two oscillator banks in parallel (Trot `gait_id=1`, Walk `gait_id=3`). The policy blends their outputs via `α`, then applies per-leg amplitude and hip offsets. This encourages periodic foot-lifting, subject to the unmodeled four-bar linkage kinematics.

### How the Policy Controls Locomotion

The RL policy isn't just blindly following a hardcoded CPG; it actively **modulates** the CPG based on the velocity commands it sees in its observations.

1. **Trot vs. Walk (`alpha`)**: ⚠️ *Divergence from prior design:* Instead of staged $\Delta\omega$, $\Delta\phi$, this uses a 9-dim continuous blend weight between two separate CPG banks (`gait_id=1` trot, `gait_id=3` walk). This reintroduces discrete gait identities rather than a continuous duty-factor formulation. Both CPGs run continuously, and `target_pos = alpha * ctrl_trot + (1.0 - alpha) * ctrl_walk`.
2. **Forward/Backward (`delta_thigh`)**: The CPG only knows how to rhythmically lift and drop the legs (up/down). To move forward or backward, the network uses the first 4 actions (`delta_thigh`) to adjust the thigh swing amplitude. By applying negative `delta_thigh` while the foot is on the ground, it pushes the ground forward, propelling the robot backward.
3. **Turning (`delta_hip`)**: To turn, the policy uses the next 4 actions (`delta_hip`). When commanded to yaw, it learns to output asymmetric `delta_hip` values (e.g. abducting the right legs and adducting the left legs) to create a rotational torque against the ground.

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

| Term | Dims | Source |
|---|---|---|
| Velocity command `[vx, vy, ω_z]` | 3 | `cfg.velocity_command` |
| Root linear velocity (body frame) | 3 | `root_lin_vel_b` |
| Root angular velocity (body frame) | 3 | `root_ang_vel_b` |
| Projected gravity (body frame) | 3 | `projected_gravity_b` |
| Joint positions (relative to default) | 12 | `joint_pos - default_joint_pos` |
| Joint velocities | 12 | `joint_vel` |
| Previous actions | 9 | `self.previous_actions` |
| CPG phase sin (4 thigh oscillators) | 4 | `sin(atan2(y, x))` |
| CPG phase cos (4 thigh oscillators) | 4 | `cos(atan2(y, x))` |

---

## Reward Function

| Term | Scale | Purpose |
|---|---|---|
| `lin_vel_xy` | +5.0 | Track commanded XY velocity (`exp(-‖err‖² / 0.25)`) |
| `ang_vel_z` | +0.5 | Track commanded yaw rate (`exp(-err² / 0.25)`) |
| `base_height` | +1.0 | Stay near 0.22 m standing height (`exp(-err² / 0.005)`) |
| `alive` | +0.1 | Survive the episode |
| `base_orientation` | −2.0 | Penalize pitch/roll tilt (`‖projected_gravity_xy‖²`) |
| `joint_deviation` | −0.5 | Stay near nominal joint configuration (`‖q - q0‖²`) |
| `action_rate` | −0.01 | Smooth actions between timesteps (`‖a_t - a_{t-1}‖²`) |
| `torque` | −0.0005 | Penalize total joint effort |
| `calf_torque` | −0.01 | Penalize unsaturated calf PD demand (prevents hyperextension) |
| `terminated` | −1.0 | Penalty on fall termination |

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
| **Run 7** | 8192 | **4000 (Active)** | **Phase 2 Fixed + Torque penalty corrected** | **~2131 @ iter 242** | **599** |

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

**Run 7 (Current — Best Run):**
- **What changed:** Applied the corrected torque penalty (`-0.0005`). No other changes.
- **Why it improved:** The gradient can now *see* the torque cost. At max stall torque the penalty is now `2.94² × 12 × 0.0005 = 51.8 points` — large enough to compete with the velocity reward and force the policy to discover efficient gaits instead of maximum-effort ones.
- **At iteration 24:** Value loss spiked to 426 (Critic re-calibrating to the new reward scale from scratch).
- **At iteration 242:** Value loss had collapsed to **6.56**, reward climbed to **2131** (+500 above previous best), action_std tightened to **0.45**. This is the cleanest and most physically honest convergence run in the project.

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
| `2607.18135v1.pdf` (in repo) | IEEE CASE 2025 — End-to-end RL locomotion on Isaac Sim (Unitree Go1, zero-shot sim-to-real) |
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